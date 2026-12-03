# Copyright 2026 Google LLC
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
"""DCP merge of partial attention results (GQA and MLA)."""

from __future__ import annotations

import os
from typing import Any, Literal, overload

import torch


def weight_by_lse(
    output: torch.Tensor, lse: torch.Tensor, group: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's `softmax_r(lse) * o_r` term of the merge over `group`.

    Args:
      output: [T, H * group, D], this rank's partial.
      lse: [T, H * group], its log-sum-exps.

    Returns:
      The weighted partial [T, H * group, D] and the merged LSE [T, H * group],
      both f32. Summing the weighted partials over `group` gives the merge.
    """
    # TODO(weiyulin): Evaluate if we need LSE and reduce to be fp32.
    lse = lse.to(torch.float32)
    lses = group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
    merged_lse = torch.logsumexp(lses, dim=0)

    # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
    weight = torch.exp(lse - merged_lse).unsqueeze(-1)
    weighted = output.to(torch.float32) * weight
    weighted = torch.where(weight > 0, weighted, torch.zeros_like(weighted))
    return weighted, merged_lse


@overload
def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: Literal[False] = False,
    rs_dtype: torch.dtype | None = None,
) -> torch.Tensor: ...


@overload
def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: Literal[True],
    rs_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: bool = False,
    rs_dtype: torch.dtype | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Mirror vllm.v1.attention.ops.dcp.cp_lse_ag_out_rs.

    Args:
      output: [T, H * group, D]
      lse: [T, H * group]
      return_lse: also return the merged LSE.
      rs_dtype: dtype the weighted terms cross the reduce-scatter in; None
        keeps f32.

    Returns:
      merged_output [T, H, D] in output.dtype, plus merged_lse [T, H] in f32
      if return_lse. Computed in f32.

    Note: we do not implement Helix-style `dcp_a2a_lse_reduce` merge (one
      a2a of output + LSE, then a local combine), as we observe no benefit
      over AG-RS on TPU topologies.
    """
    if group is None or int(group.world_size) == 1:
        return (output, lse) if return_lse else output

    weighted, merged_lse = weight_by_lse(output, lse, group)
    ws = int(group.world_size)
    use_fp8_rs = os.environ.get("TPU_K3_SP_FP8_RS", "0") == "1"
    use_int8_rs = os.environ.get("TPU_K3_SP_INT8_RS", "0") == "1"
    if (
        (use_fp8_rs or use_int8_rs)
        and ws > 1
        and weighted.ndim == 3
        and weighted.shape[0] >= 512
        and weighted.shape[1] % ws == 0
        and weighted.shape[-1] >= 256
    ):
        from vllm_torchtpu.distributed.collectives import all_to_all

        t_dim, h_tot, d_dim = weighted.shape
        h_loc = h_tot // ws
        if use_fp8_rs:
            w_f32 = weighted.to(torch.float32)
            scale = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 448.0
            q = (
                torch.clamp(w_f32 / scale, -448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .view(torch.int8)
            )
            q_send = q.reshape(t_dim, ws, h_loc, d_dim).transpose(0, 1).contiguous()
            s_send = (
                scale.to(torch.bfloat16)
                .reshape(t_dim, ws, h_loc, 1)
                .transpose(0, 1)
                .contiguous()
            )
            q_recv = all_to_all(q_send, group)
            s_recv = all_to_all(s_send, group)
            merged = (
                (
                    q_recv.view(torch.float8_e4m3fn).to(torch.float32)
                    * s_recv.to(torch.float32)
                )
                .sum(dim=0)
                .to(output.dtype)
            )
        else:
            scale = weighted.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
            q = torch.clamp(torch.round(weighted / scale), -127.0, 127.0).to(torch.int8)
            q_send = q.reshape(t_dim, ws, h_loc, d_dim).transpose(0, 1).contiguous()
            s_send = (
                scale.to(torch.bfloat16)
                .reshape(t_dim, ws, h_loc, 1)
                .transpose(0, 1)
                .contiguous()
            )
            q_recv = all_to_all(q_send, group)
            s_recv = all_to_all(s_send, group)
            merged = (
                (q_recv.to(torch.float32) * s_recv.to(torch.float32))
                .sum(dim=0)
                .to(output.dtype)
            )
    else:
        if rs_dtype is not None:
            weighted = weighted.to(rs_dtype)
        merged = group.reduce_scatter(weighted.contiguous(), dim=1).to(output.dtype)
    if not return_lse:
        return merged

    heads = merged.shape[1]
    start = int(group.rank_in_group) * heads
    return merged, merged_lse[:, start : start + heads]
