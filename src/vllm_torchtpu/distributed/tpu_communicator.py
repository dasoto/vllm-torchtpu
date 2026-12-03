# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TPU device communicator for EP across data-parallel engines.

Dispatch gathers tokens across DP ranks that share the same TP rank. Combine
sums those matching-TP partials across DP and returns this DP rank's token
slice. vLLM's existing ``reduce_results`` TP all-reduce remains responsible for
the final TP-side reduction. Callers must pass equal token counts on each DP
rank.
"""

import os

import torch
import torch.distributed._functional_collectives as funcol
from vllm.distributed.device_communicators.base_device_communicator import (
    All2AllManagerBase,
    DeviceCommunicatorBase,
)
from vllm.distributed.parallel_state import get_dp_group, get_ep_group

from vllm_torchtpu.distributed.hier_reduce_scatter import moe_combine_reduce_scatter


class TpuNullAll2AllManager(All2AllManagerBase):
    """Probe-only stub; TPU EP dispatch/combine never goes through it."""


class TpuDeviceCommunicator(DeviceCommunicatorBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # TPU performs EP dispatch/combine directly (see dispatch/combine
        # below), not through an all2all manager. The stub only satisfies
        # vLLM's DP>1 + MoE fault-tolerance probe
        # (support_fault_tolerance=False); it is never used for compute.
        if self.use_all2all:
            self.all2all_manager = TpuNullAll2AllManager(self.cpu_group)

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Functional all-gather avoiding concrete ``torch.empty(SymInt)`` on TPU."""
        if self.world_size == 1 or self.device_group is None:
            return input_
        if dim < 0:
            dim += input_.dim()
        if (
            dim != 0
            and os.environ.get("TPU_NATIVE_DIM_COLLECTIVES", "1") != "0"
            and input_.ndim >= 2
            and input_.shape[0]
            >= int(os.environ.get("TPU_NATIVE_DIM_COLLECTIVES_MIN_TOKENS", "512") or "512")
        ):
            tpu_ops = getattr(getattr(torch, "tpu", None), "ops", None)
            if tpu_ops is not None and hasattr(tpu_ops, "all_gather_dim"):
                return tpu_ops.all_gather_dim(input_.contiguous(), dim, self.device_group)
        out = funcol.all_gather_single(input_.contiguous(), 0, self.device_group)
        if isinstance(out, funcol.AsyncCollectiveTensor):
            out = out.wait()
        if dim == 0:
            return out
        static_tail = tuple(int(s) for s in input_.shape[1:])
        out = out.reshape((self.world_size, -1) + static_tail)
        out = out.movedim(0, dim)
        return out.reshape(
            (-1,)
            + static_tail[: dim - 1]
            + (self.world_size * static_tail[dim - 1],)
            + static_tail[dim:]
        )

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Functional reduce-scatter avoiding concrete ``torch.empty(SymInt)`` on TPU."""
        if self.world_size == 1 or self.device_group is None:
            return input_
        if dim < 0:
            dim += input_.dim()
        if (
            dim != 0
            and os.environ.get("TPU_NATIVE_DIM_REDUCE_SCATTER", "0") == "1"
            and input_.ndim >= 2
            and input_.shape[0]
            >= int(os.environ.get("TPU_NATIVE_DIM_COLLECTIVES_MIN_TOKENS", "512") or "512")
        ):
            tpu_ops = getattr(getattr(torch, "tpu", None), "ops", None)
            if tpu_ops is not None and hasattr(tpu_ops, "reduce_scatter_dim"):
                return tpu_ops.reduce_scatter_dim(
                    input_.contiguous(), dim, self.device_group, reduce_op="sum"
                )
        input_tensor = input_.movedim(0, dim).contiguous()
        out = funcol.reduce_scatter_single(
            input_tensor, "sum", 0, self.device_group
        )
        if isinstance(out, funcol.AsyncCollectiveTensor):
            out = out.wait()
        return out.movedim(0, dim).contiguous()

    def _moe_group(self, is_sequence_parallel: bool):
        group = get_ep_group() if is_sequence_parallel else get_dp_group()
        return group if group.world_size > 1 else None

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors=None,
    ):
        if extra_tensors is not None:
            raise NotImplementedError(
                "extra_tensors is not supported by TpuDeviceCommunicator"
            )
        group = self._moe_group(is_sequence_parallel)
        if group is None:
            return hidden_states, router_logits
        hidden_states = group.all_gather(hidden_states, dim=0)
        router_logits = group.all_gather(router_logits, dim=0)
        return hidden_states, router_logits

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors=None,
    ):
        if extra_tensors is not None:
            raise NotImplementedError(
                "extra_tensors is not supported by TpuDeviceCommunicator"
            )
        group = self._moe_group(is_sequence_parallel)
        if group is None:
            return hidden_states, topk_weights, topk_ids
        hidden_states = group.all_gather(hidden_states, dim=0)
        topk_weights = group.all_gather(topk_weights, dim=0)
        topk_ids = group.all_gather(topk_ids, dim=0)
        return hidden_states, topk_weights, topk_ids

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        group = self._moe_group(is_sequence_parallel)
        if group is None:
            return hidden_states
        return moe_combine_reduce_scatter(group, hidden_states)
