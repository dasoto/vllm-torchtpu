# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Kiloblox merged P2P sparse all-to-all EP MoE for Kimi K3.1 decode.

Replaces dense EP all-gather/all-reduce and XLA ``ragged_all_to_all`` on decode
steps with direct per-row ``pltpu.make_async_remote_copy`` point-to-point DMAs
over the 1D EP mesh (``EP_AXIS_NAME``), one merged ``gmm_v2`` pair over all
local experts, and a fused exit-fold kernel that performs the weighted K-term
combine, ``routed_expert_norm``, and TP broadcast under the layer's single
barrier semaphore wave (zero extra barriers, zero post-MoE TP all-gather).

Supports arbitrary ``B_dp`` vs ``tp_size`` ratios, including ``B_dp < tp_size``
(e.g. ``B_dp=2`` on ``TP=8, DP=16, EP=128`` where 2 of 8 TP ranks own real
token slots and 6 send zero rows) as well as ``B_dp >= tp_size`` (e.g.
``B_dp=96`` on ``TP=16, DP=8, EP=128``, ``bps=6`` slots/chip).
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P
from torch_tpu._internal.pallas import jax_op

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    ep_rank_order,
    ep_token_replica_groups,
)
from vllm_torchtpu.kernels.fused_moe.v2.layer import _relabel_expert_ids_to_mesh_order
from vllm_torchtpu.kernels.megablox.gmm_v2 import get_packing_factor
from vllm_torchtpu.layers.core.fused_moe_gmm import gmm_wrapper
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

KILOBLOX_EP_MOE_OP_ATTR = "_kiloblox_ep_moe_op"
_ALIGNMENT = 8
_FORWARD_COLLECTIVE_ID = 0
# Cap for VMEM-resident receive trays (2 trays = forward + transpose).
_MAX_VMEM_TRAYS_BYTES = 20 * 1024 * 1024
_OPS: dict[tuple[Any, ...], Any] = {}
_TP_META_BUFFERS: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = {}

Ref = Any


def _block_spec_from_array(x: Any, force_any: bool = False) -> pl.BlockSpec:
    if (
        isinstance(x, pltpu.SemaphoreType)
        or x.dtype == pltpu.SemaphoreType.DMA(()).dtype
    ):
        return pl.BlockSpec(memory_space=pltpu.MemorySpace.SEMAPHORE)
    if not x.shape:
        return pl.BlockSpec(memory_space=pltpu.MemorySpace.SEMAPHORE)
    if force_any:
        return pl.BlockSpec(memory_space=pl.ANY)
    if x.dtype in (jnp.uint32, jnp.int32, jnp.uint16, jnp.int16):
        return pl.BlockSpec(memory_space=pltpu.MemorySpace.SMEM)
    return pl.BlockSpec(memory_space=pl.ANY)


def _color_dma_operands(tree: Any, *, vmem_recv_trays: bool = False) -> Any:
    """Explicitly color ANY-space DMA operands so MSA never relocates live trays."""

    def _color(path: Any, x: Any) -> Any:
        if (
            isinstance(x, pltpu.SemaphoreType)
            or x.dtype == pltpu.SemaphoreType.DMA(()).dtype
            or not x.shape
            or x.dtype in (jnp.uint32, jnp.int32, jnp.uint16, jnp.int16)
        ):
            return x
        is_recv_tray = any(
            getattr(entry, "name", None) in ("forward_x_recv", "transpose_x_recv")
            for entry in path
        )
        space = (
            pltpu.MemorySpace.VMEM
            if (vmem_recv_trays and is_recv_tray)
            else pltpu.MemorySpace.HBM
        )
        return pltpu.with_memory_space_constraint(x, space)

    return jax.tree_util.tree_map_with_path(_color, tree)


def _call_kernel(
    kernel: Callable[..., Any],
    args: tuple[Any, ...] = (),
    inout: tuple[Any, ...] = (),
    output: tuple[Any, ...] = (),
    any_args: tuple[Any, ...] = (),
    scoped: dict[str, Any] | None = None,
    compiler_params: pltpu.CompilerParams | None = None,
    allow_pin: bool = True,
    vmem_recv_trays: bool = False,
    **kwargs: Any,
) -> tuple[Any, ...]:
    if scoped is None:
        scoped = {}
    if compiler_params is None:
        compiler_params = pltpu.CompilerParams()
    args = _color_dma_operands(args, vmem_recv_trays=vmem_recv_trays)
    inout = _color_dma_operands(inout, vmem_recv_trays=vmem_recv_trays)
    any_args = _color_dma_operands(any_args, vmem_recv_trays=vmem_recv_trays)
    compiler_params = dataclasses.replace(
        compiler_params,
        allow_collective_id_without_custom_barrier=True,
    )

    in_specs = jax.tree.map(
        functools.partial(_block_spec_from_array, force_any=not allow_pin), args
    )
    any_specs = jax.tree.map(
        functools.partial(_block_spec_from_array, force_any=True), any_args
    )
    inout_specs = jax.tree.map(
        functools.partial(_block_spec_from_array, force_any=not allow_pin), inout
    )
    out_specs = jax.tree.map(
        functools.partial(_block_spec_from_array, force_any=not allow_pin), output
    )
    io_aliasing = {i: i for i in range(len(jax.tree.leaves(inout_specs)))}

    def wrapped_kernel(
        inout_in_args: Any,
        in_args: Any,
        any_in_args: Any,
        inout_out_args: Any,
        out_args: Any,
    ) -> None:
        del inout_out_args
        pl.run_scoped(
            functools.partial(kernel, *in_args, *inout_in_args, *out_args, *any_in_args),
            **scoped,
        )

    aliased_args, out_args = pl.pallas_call(
        wrapped_kernel,
        in_specs=(inout_specs, in_specs, any_specs),
        out_specs=(inout_specs, out_specs),
        out_shape=(
            inout,
            jax.tree.map(
                lambda x: pltpu.SMEM(x.shape, dtype=x.dtype)
                if _block_spec_from_array(x).memory_space == pltpu.MemorySpace.SMEM
                else x,
                output,
            ),
        ),
        input_output_aliases=io_aliasing,
        compiler_params=compiler_params,
        **kwargs,
    )(inout, args, any_args)
    return (*aliased_args, *out_args)


def _pin_hbm(x: jax.Array) -> jax.Array:
    """Re-define ``x`` as HBM-required so MSA cannot relocate it during DMAs."""

    def kernel(x_ref: Any, o_ref: Any) -> None:
        del x_ref, o_ref

    return pl.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=pltpu.HBM(shape=x.shape, dtype=x.dtype),
        input_output_aliases={0: 0},
        name="kiloblox_pin_hbm",
    )(x)


def _reshape_slice(
    x: jax.Array,
    ragged_size: jax.Array,
    pack_into: jax.Array | None,
    *,
    buffer_idx: jax.Array,
    packing_dim: int,
    memory_space: Any,
) -> jax.Array:
    """Ragged retile between ``[1, M_cap, ALIGN, D/ALIGN]`` and ``[M_cap, D]``."""
    if pack_into is not None:
        chunk_size, feature_dim = x.shape
    else:
        chunk_size = x.shape[1]
        feature_dim = x.shape[2] * x.shape[3]

    if chunk_size < 8 or chunk_size % 8 != 0 or feature_dim < 2048:
        if pack_into is not None:
            packed = x.reshape(chunk_size, packing_dim, feature_dim // packing_dim)
            return pack_into.at[buffer_idx[0]].set(packed)
        slot = jax.lax.dynamic_slice_in_dim(x, buffer_idx[0], 1, axis=0)
        return slot.reshape(chunk_size, feature_dim)

    if pack_into is not None and memory_space in (
        pltpu.MemorySpace.HBM,
        pltpu.MemorySpace.VMEM,
    ):
        pack_into = pltpu.with_memory_space_constraint(pack_into, memory_space)

    unpacked_window = (8, feature_dim)
    buffer_window = (1, 8, packing_dim, feature_dim // packing_dim)
    unpacked_spec = pl.BlockSpec(unpacked_window, index_map=lambda i, _: (i, 0))
    buffer_spec = pl.BlockSpec(
        buffer_window, index_map=lambda i, buf_idx: (buf_idx[0], i, 0, 0)
    )

    def reshape_kernel(idx: Any, in_ref: Any, *out_refs: Any) -> None:
        del idx
        out_ref = out_refs[-1]
        out_ref[...] = (
            in_ref[...]
            .astype(jnp.float32)
            .reshape(out_ref.shape)
            .astype(out_ref.dtype)
        )

    if pack_into is not None:
        out_shape = memory_space(pack_into.shape, pack_into.dtype)
        out_spec = buffer_spec
        in_specs = [unpacked_spec, out_spec]
        inputs: tuple[Any, ...] = (buffer_idx, x, pack_into)
        aliases = {2: 0}
    else:
        out_shape = memory_space((chunk_size, feature_dim), x.dtype)
        out_spec = unpacked_spec
        in_specs = [buffer_spec]
        inputs = (buffer_idx, x)
        aliases = {}

    return pl.pallas_call(
        reshape_kernel,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(pl.cdiv(jnp.uint32(ragged_size), jnp.uint32(8)),),
            in_specs=in_specs,
            out_specs=out_spec,
        ),
        input_output_aliases=aliases,
        name="kiloblox_retile_slice",
    )(*inputs)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ReceiveState:
    forward_x_recv: Any  # [EP, E_local, Bps, ALIGN, D/ALIGN]
    count_recv: Any  # [EP, 128] u32 (SMEM)
    total_count_send: Any  # [1] u32 (SMEM)
    data_send_sem: Ref
    data_recv_sem: Ref
    count_recv_sem: Ref
    transpose_x_recv: Any  # [EP, E_local, Bps, ALIGN, D/ALIGN]
    transpose_send_sem: Ref
    transpose_recv_sem: Ref
    exit_send: Any  # [Bps, ALIGN, D/ALIGN]
    exit_recv: Any  # [rows_per_group, ALIGN, D/ALIGN]
    exit_send_sem: Ref
    exit_recv_sem: Ref


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ReceivedDataSources:
    group_sizes: Any  # [E_local] u32 (SMEM)
    num_source_devices: Any  # [E_local] u32 (SMEM)
    source_device_list: Any  # [E_local * EP + 1] u32 (SMEM)
    source_device_counts: Any  # [E_local * EP + 1] u32 (SMEM)


def _global_barrier_and_allocate(
    x: jax.Array,
    *,
    bps: int,
    groups_per_device: int,
    rows_per_group: int,
    axis_name: str,
    recv_trays_vmem: bool,
) -> ReceiveState:
    axis_size = jax.lax.axis_size(axis_name)
    tray_space = pltpu.VMEM if recv_trays_vmem else pltpu.HBM
    recv_shape = (axis_size, groups_per_device, bps, *x.shape[1:])
    align, dpa = x.shape[1], x.shape[2]
    to_alloc = ReceiveState(
        forward_x_recv=tray_space(shape=recv_shape, dtype=x.dtype),
        count_recv=pltpu.SMEM(shape=(axis_size, 128), dtype=jnp.uint32),
        total_count_send=pltpu.SMEM(shape=(1,), dtype=jnp.uint32),
        data_send_sem=pltpu.SemaphoreType.DMA(()),
        data_recv_sem=pltpu.SemaphoreType.DMA((groups_per_device,)),
        count_recv_sem=pltpu.SemaphoreType.DMA(()),
        transpose_x_recv=tray_space(shape=recv_shape, dtype=x.dtype),
        transpose_send_sem=pltpu.SemaphoreType.DMA(()),
        transpose_recv_sem=pltpu.SemaphoreType.DMA(()),
        exit_send=pltpu.HBM(shape=(bps, align, dpa), dtype=x.dtype),
        exit_recv=pltpu.HBM(shape=(rows_per_group, align, dpa), dtype=x.dtype),
        exit_send_sem=pltpu.SemaphoreType.DMA(()),
        exit_recv_sem=pltpu.SemaphoreType.DMA(()),
    )

    def kernel(*_: Any) -> None:
        barrier_sem = pltpu.get_barrier_semaphore()
        for i in range(axis_size):
            pl.semaphore_signal(
                barrier_sem, 1, device_id={axis_name: i}, core_index=0
            )

    with xla_metadata.set_xla_metadata(
        async_type="collective-start",
        latency_metadata="300000",
        scheduler_hint="force_delay",
    ):
        return pl.pallas_call(
            kernel,
            out_specs=jax.tree.map(_block_spec_from_array, to_alloc),
            out_shape=jax.tree.map(
                lambda leaf: pltpu.SMEM(leaf.shape, dtype=leaf.dtype)
                if _block_spec_from_array(leaf).memory_space == pltpu.MemorySpace.SMEM
                else leaf,
                to_alloc,
            ),
            compiler_params=pltpu.CompilerParams(
                collective_id=_FORWARD_COLLECTIVE_ID,
                has_side_effects=pltpu.SideEffectType.DATAFLOW_SIDE_EFFECTING,
                flags=(
                    dict(
                        XLA_TPU_STORE_TO_LOAD_FORWARDING_WINDOW=99999,
                        XLA_TPU_SCHEDULE_ACROSS_SFLAG_OPS=True,
                    )
                    if pltpu.get_tpu_info().generation >= 7
                    else {}
                ),
            ),
            name="kiloblox_barrier_allocate",
        )()


def _start_forward_a2a(
    x: jax.Array,  # [K * Bps, ALIGN, D/ALIGN]
    expert_choices: jax.Array,  # [K * Bps] u32
    recv_state: ReceiveState,
    *,
    bps: int,
    groups_per_device: int,
    axis_name: str,
    recv_trays_vmem: bool,
    plan_sources: tuple[int, ...],
) -> tuple[ReceiveState, ReceivedDataSources]:
    assert groups_per_device <= 128
    axis_size = jax.lax.axis_size(axis_name)
    num_experts = axis_size * groups_per_device
    max_tokens_sent_per_phase = min(x.shape[0], bps * axis_size)
    plan_trailing = plan_sources[-1] != axis_size - 1

    def kernel(
        x_ref: Any,
        expert_choices_ref: Any,
        recv_state_ref: ReceiveState,
        received_ref: ReceivedDataSources,
        zero_recv_offsets_ref: Any,
        *,
        local_send_counts_ref: Any,
        send_batch_offset_ref: Any,
        recv_offsets_ref: Any,
        local_expert_counts_ref: Any,
        send_counts_sem: Any,
        local_sem: Any,
    ) -> None:
        my_id = jnp.uint32(jax.lax.axis_index(axis_name))
        recv_state_ref.total_count_send[0] = 0
        pltpu.async_copy(zero_recv_offsets_ref, recv_offsets_ref, local_sem)

        # (1) Complete layer barrier.
        barrier_sem = pltpu.get_barrier_semaphore()
        pl.semaphore_wait(barrier_sem, axis_size)

        # (2) Count tokens sent to each (device, local_expert).
        for i in range(axis_size):
            for j in range(groups_per_device):
                local_expert_counts_ref[i, j] = 0
        for i in range(x.shape[0]):
            target_expert = expert_choices_ref[i]
            target_device = target_expert // groups_per_device
            local_expert_counts_ref[
                target_device, target_expert % groups_per_device
            ] += jax.lax.select(target_expert == num_experts, 0, 1)

        # (3) Send count rows to all peers.
        for i in range(axis_size):
            pltpu.make_async_remote_copy(
                src_ref=local_expert_counts_ref.at[i],
                dst_ref=recv_state_ref.count_recv.at[my_id],
                send_sem=send_counts_sem,
                recv_sem=recv_state_ref.count_recv_sem,
                device_id={axis_name: i},
            ).start()

        # (4) Partition outgoing rows by expert phase.
        for i in range(groups_per_device):
            local_send_counts_ref[i] = 0
        for i in range(x.shape[0]):
            target_expert = expert_choices_ref[i]
            valid_expert = target_expert != num_experts
            target_phase = target_expert % groups_per_device
            phase_offset = local_send_counts_ref[target_phase]
            send_batch_offset_ref[target_phase, phase_offset] = jnp.where(
                valid_expert, i, send_batch_offset_ref[target_phase, phase_offset]
            )
            local_send_counts_ref[target_phase] = (
                phase_offset + valid_expert.astype(phase_offset.dtype)
            )

        # (5) Wait for SMEM recv offsets init.
        pltpu.make_async_copy(
            zero_recv_offsets_ref, recv_offsets_ref, local_sem
        ).wait()

        # (6) Issue per-row remote DMAs grouped by local expert phase.
        for i in range(groups_per_device):
            send_count = local_send_counts_ref[i]
            recv_state_ref.total_count_send[0] += send_count

            @pl.loop(0, send_count)
            def _(j: Any, i: int = i) -> None:
                source_offset = send_batch_offset_ref[i, j]
                target_expert = expert_choices_ref[source_offset]
                target_device = target_expert // groups_per_device
                target_offset = recv_offsets_ref[target_expert]
                recv_offsets_ref[target_expert] = target_offset + 1
                pltpu.make_async_remote_copy(
                    src_ref=x_ref.at[source_offset],
                    dst_ref=recv_state_ref.forward_x_recv.at[my_id, i, target_offset],
                    send_sem=recv_state_ref.data_send_sem,
                    recv_sem=recv_state_ref.data_recv_sem.at[i],
                    device_id={axis_name: target_device},
                ).start()

        # (7) Wait for all peers' count rows.
        pltpu.make_async_copy(
            src_ref=recv_state_ref.count_recv,
            dst_ref=recv_state_ref.count_recv,
            sem=recv_state_ref.count_recv_sem,
        ).wait()

        # (8) Compact non-zero sources into the reshuffle plan.
        for j in range(groups_per_device):
            pointer = jnp.uint32(j * axis_size)
            group_tokens = jnp.uint32(0)
            for i in plan_sources:
                num_tokens = recv_state_ref.count_recv[i, j]
                received_ref.source_device_list[pointer] = i
                received_ref.source_device_counts[pointer] = num_tokens
                pointer = jnp.where(num_tokens > 0, pointer + jnp.uint32(1), pointer)
                group_tokens += num_tokens
            if plan_trailing:
                received_ref.source_device_list[pointer] = axis_size - 1
                received_ref.source_device_counts[pointer] = jnp.uint32(0)
            received_ref.group_sizes[j] = group_tokens
            received_ref.num_source_devices[j] = pointer - j * axis_size

        # (9) Drain outgoing count DMAs.
        pltpu.make_async_copy(
            src_ref=recv_state_ref.count_recv,
            dst_ref=recv_state_ref.count_recv,
            sem=send_counts_sem,
        ).wait()

    output = (
        ReceivedDataSources(
            group_sizes=jax.ShapeDtypeStruct((groups_per_device,), dtype=jnp.uint32),
            num_source_devices=jax.ShapeDtypeStruct(
                (groups_per_device,), dtype=jnp.uint32
            ),
            source_device_list=jax.ShapeDtypeStruct(
                (axis_size * groups_per_device + 1,), dtype=jnp.uint32
            ),
            source_device_counts=jax.ShapeDtypeStruct(
                (axis_size * groups_per_device + 1,), dtype=jnp.uint32
            ),
        ),
    )
    scoped = dict(
        local_send_counts_ref=pltpu.SMEM((groups_per_device,), dtype=jnp.uint32),
        send_batch_offset_ref=pltpu.SMEM(
            (groups_per_device, max_tokens_sent_per_phase), dtype=jnp.uint32
        ),
        recv_offsets_ref=pltpu.SMEM((num_experts,), dtype=jnp.uint32),
        local_expert_counts_ref=pltpu.SMEM((axis_size + 1, 128), dtype=jnp.uint32),
        send_counts_sem=pltpu.SemaphoreType.DMA,
        local_sem=pltpu.SemaphoreType.DMA,
    )
    with xla_metadata.set_xla_metadata(
        async_type="collective-done",
        latency_metadata="300000",
    ):
        res = _call_kernel(
            kernel,
            args=(x, expert_choices),
            any_args=(jnp.zeros(num_experts, dtype=jnp.uint32),),
            inout=(recv_state,),
            output=output,
            scoped=scoped,
            compiler_params=pltpu.CompilerParams(collective_id=_FORWARD_COLLECTIVE_ID),
            vmem_recv_trays=recv_trays_vmem,
            name="kiloblox_start_forward_a2a",
        )
    return res[0], res[1]


def _collect_all_groups(
    recv_state: ReceiveState,
    received_sources: ReceivedDataSources,
    *,
    bps: int,
    groups_per_device: int,
    axis_name: str,
    recv_trays_vmem: bool,
) -> tuple[ReceiveState, jax.Array]:
    axis_size = jax.lax.axis_size(axis_name)
    x_recv = recv_state.forward_x_recv
    raw_cap = axis_size * groups_per_device * bps
    m_cap = ((raw_cap + 7) // 8) * 8

    def kernel(
        received_ref: ReceivedDataSources,
        recv_state_ref: ReceiveState,
        packed_ref: Any,
        *,
        local_sem: Any,
    ) -> None:
        offset = jnp.int32(0)
        for j in range(groups_per_device):
            group_size = received_ref.group_sizes[j]
            pltpu.make_async_copy(
                src_ref=packed_ref.at[0, pl.ds(0, group_size)],
                dst_ref=packed_ref.at[0, pl.ds(0, group_size)],
                sem=recv_state_ref.data_recv_sem.at[j],
            ).wait()

            num_sources = received_ref.num_source_devices[j].astype(jnp.int32)
            base = j * axis_size

            def copy_body(i: Any, off: Any, base: int = base, j: int = j) -> Any:
                src_dev = received_ref.source_device_list[base + i]
                cnt = received_ref.source_device_counts[base + i]
                pltpu.make_async_copy(
                    src_ref=recv_state_ref.forward_x_recv.at[src_dev, j, pl.ds(0, cnt)],
                    dst_ref=packed_ref.at[0, pl.ds(off, cnt)],
                    sem=local_sem,
                ).start()
                return off + cnt

            offset = jax.lax.fori_loop(0, num_sources, copy_body, offset)

        pltpu.make_async_copy(
            src_ref=packed_ref.at[0, pl.ds(0, offset)],
            dst_ref=packed_ref.at[0, pl.ds(0, offset)],
            sem=local_sem,
        ).wait()

    packed_spec = pltpu.HBM(shape=(1, m_cap, *x_recv.shape[3:]), dtype=x_recv.dtype)
    res = _call_kernel(
        kernel,
        args=(received_sources,),
        inout=(recv_state,),
        output=(packed_spec,),
        scoped=dict(local_sem=pltpu.SemaphoreType.DMA),
        compiler_params=pltpu.CompilerParams(collective_id=_FORWARD_COLLECTIVE_ID),
        vmem_recv_trays=recv_trays_vmem,
        name="kiloblox_collect_all_groups",
    )
    return res[0], res[1]


def _send_merged(
    recv_state: ReceiveState,
    received_sources: ReceivedDataSources,
    packed: jax.Array,
    x: jax.Array,
    *,
    groups_per_device: int,
    axis_name: str,
    recv_trays_vmem: bool,
) -> tuple[ReceiveState, jax.Array, jax.Array]:
    axis_size = jax.lax.axis_size(axis_name)

    def kernel(
        received_ref: ReceivedDataSources,
        recv_state_ref: ReceiveState,
        packed_ref: Any,
        x_ref: Any,
    ) -> None:
        my_id = jax.lax.axis_index(axis_name)
        offset = jnp.int32(0)
        for j in range(groups_per_device):
            num_sources = received_ref.num_source_devices[j].astype(jnp.int32)
            base = j * axis_size

            def send_body(i: Any, off: Any, base: int = base, j: int = j) -> Any:
                target_dev = received_ref.source_device_list[base + i]
                cnt = received_ref.source_device_counts[base + i]
                pltpu.make_async_remote_copy(
                    src_ref=packed_ref.at[0, pl.ds(off, cnt)],
                    dst_ref=recv_state_ref.transpose_x_recv.at[
                        my_id, j, pl.ds(0, cnt)
                    ],
                    send_sem=recv_state_ref.transpose_send_sem,
                    recv_sem=recv_state_ref.transpose_recv_sem,
                    device_id={axis_name: target_dev},
                ).start()
                return off + cnt

            offset = jax.lax.fori_loop(0, num_sources, send_body, offset)

        tokens_sent = recv_state_ref.total_count_send[0]
        pltpu.make_async_copy(
            src_ref=x_ref.at[pl.ds(0, tokens_sent)],
            dst_ref=x_ref.at[pl.ds(0, tokens_sent)],
            sem=recv_state_ref.data_send_sem,
        ).wait()

    with xla_metadata.set_xla_metadata(
        async_type="collective-start",
        latency_metadata="300000",
    ):
        res = _call_kernel(
            kernel,
            args=(received_sources,),
            inout=(recv_state, packed, x),
            compiler_params=pltpu.CompilerParams(collective_id=_FORWARD_COLLECTIVE_ID),
            vmem_recv_trays=recv_trays_vmem,
            name="kiloblox_send_merged",
        )
    return res[0], res[1], res[2]


def _finish_merged(
    recv_state: ReceiveState,
    received_sources: ReceivedDataSources,
    packed: jax.Array,
    x: jax.Array,
    expert_choices: jax.Array,
    *,
    groups_per_device: int,
    axis_name: str,
    recv_trays_vmem: bool,
) -> tuple[ReceiveState, jax.Array]:
    axis_size = jax.lax.axis_size(axis_name)
    num_experts = groups_per_device * axis_size

    def kernel(
        received_ref: ReceivedDataSources,
        src_choices_ref: Any,
        recv_state_ref: ReceiveState,
        packed_ref: Any,
        x_ref: Any,
        *,
        reshuffle_sem: Any,
        recv_offsets_ref: Any,
    ) -> None:
        tokens_sent = recv_state_ref.total_count_send[0]
        pltpu.make_async_copy(
            src_ref=x_ref.at[pl.ds(0, tokens_sent)],
            dst_ref=x_ref.at[pl.ds(0, tokens_sent)],
            sem=recv_state_ref.transpose_recv_sem,
        ).wait()

        for i in range(axis_size):
            for j in range(groups_per_device):
                recv_offsets_ref[i, j] = 0

        for i in range(src_choices_ref.shape[0]):
            target_expert = src_choices_ref[i]
            target_dev = target_expert // groups_per_device
            expert_grp = target_expert % groups_per_device

            @pl.when(target_expert != num_experts)
            def _(
                i: int = i,
                target_dev: Any = target_dev,
                expert_grp: Any = expert_grp,
            ) -> None:
                pltpu.make_async_copy(
                    src_ref=recv_state_ref.transpose_x_recv.at[
                        target_dev,
                        expert_grp,
                        recv_offsets_ref[target_dev, expert_grp],
                    ],
                    dst_ref=x_ref.at[i],
                    sem=reshuffle_sem,
                ).start()
                recv_offsets_ref[target_dev, expert_grp] += 1

        pltpu.make_async_copy(
            src_ref=x_ref.at[pl.ds(0, tokens_sent)],
            dst_ref=x_ref.at[pl.ds(0, tokens_sent)],
            sem=reshuffle_sem,
        ).wait()

        offset = jnp.int32(0)
        for j in range(groups_per_device):
            num_sources = received_ref.num_source_devices[j].astype(jnp.int32)
            base = j * axis_size

            def count_body(i: Any, off: Any, base: int = base) -> Any:
                return off + received_ref.source_device_counts[base + i]

            offset = jax.lax.fori_loop(0, num_sources, count_body, offset)

        pltpu.make_async_copy(
            src_ref=packed_ref.at[0, pl.ds(0, offset)],
            dst_ref=packed_ref.at[0, pl.ds(0, offset)],
            sem=recv_state_ref.transpose_send_sem,
        ).wait()

    with xla_metadata.set_xla_metadata(
        async_type="collective-done",
        latency_metadata="300000",
    ):
        res = _call_kernel(
            kernel,
            args=(received_sources, expert_choices),
            inout=(recv_state, packed, x),
            scoped=dict(
                reshuffle_sem=pltpu.SemaphoreType.DMA,
                recv_offsets_ref=pltpu.SMEM(
                    (axis_size, groups_per_device), dtype=jnp.uint32
                ),
            ),
            compiler_params=pltpu.CompilerParams(collective_id=_FORWARD_COLLECTIVE_ID),
            vmem_recv_trays=recv_trays_vmem,
            name="kiloblox_finish_merged",
        )
    return res[0], res[2]


def _exit_fold_combine_send(
    recv_state: ReceiveState,
    a2a_t: jax.Array,  # [K * Bps, ALIGN, D/ALIGN]
    weights: jax.Array,  # [Bps, K] f32
    norm_scale: jax.Array | None,  # [ALIGN, D/ALIGN] or None
    tp_meta: jax.Array,  # [1, tp_size + 1] int32: [my_tp_slot, peer_0, ..., peer_{tp-1}]
    *,
    rows_per_group: int,
    tp_size: int,
    epsilon: float,
    axis_name: str,
    recv_trays_vmem: bool,
) -> ReceiveState:
    kbps, align, dpa = a2a_t.shape
    bps, k = weights.shape
    assert kbps == k * bps
    apply_norm = norm_scale is not None
    scale_arg = (
        norm_scale
        if norm_scale is not None
        else jnp.ones((align, dpa), dtype=a2a_t.dtype)
    )

    def kernel(
        a2a_ref: Any,
        weights_ref: Any,
        scale_ref: Any,
        tp_meta_ref: Any,
        recv_state_ref: ReceiveState,
        *,
        rows_v: Any,
        scale_v: Any,
        out_v: Any,
        local_sem: Any,
        store_sem: Any,
    ) -> None:
        my_m = tp_meta_ref[0, 0]
        pltpu.make_async_copy(src_ref=a2a_ref, dst_ref=rows_v, sem=local_sem).start()
        if apply_norm:
            pltpu.make_async_copy(
                src_ref=scale_ref, dst_ref=scale_v, sem=local_sem
            ).start()
        pltpu.make_async_copy(src_ref=a2a_ref, dst_ref=rows_v, sem=local_sem).wait()
        if apply_norm:
            pltpu.make_async_copy(
                src_ref=scale_ref, dst_ref=scale_v, sem=local_sem
            ).wait()

        inv_l = 1.0 / float(align * dpa)
        for j in range(bps):
            acc = jnp.zeros((align, dpa), jnp.float32)
            for i in range(k):
                w_ji = weights_ref[j, i]
                acc = acc + w_ji * rows_v[i * bps + j].astype(jnp.float32)
            r16 = acc.astype(a2a_ref.dtype)
            if apply_norm:
                # Match vLLM TPU RMSNorm (ir_ops.py): FP32 variance + weight multiply.
                xf = r16.astype(jnp.float32)
                var = jnp.sum(xf * xf) * inv_l
                out_v[j] = (
                    xf
                    * jax.lax.rsqrt(var + epsilon)
                    * scale_v[...].astype(jnp.float32)
                ).astype(a2a_ref.dtype)
            else:
                out_v[j] = r16

        pltpu.make_async_copy(
            src_ref=out_v, dst_ref=recv_state_ref.exit_send, sem=store_sem
        ).start()
        pltpu.make_async_copy(
            src_ref=out_v, dst_ref=recv_state_ref.exit_send, sem=store_sem
        ).wait()

        for j in range(bps):
            s = my_m * bps + j

            @pl.when(s < rows_per_group)
            def _(j: int = j, s: Any = s) -> None:
                for p in range(tp_size):
                    peer_d = tp_meta_ref[0, 1 + p]
                    pltpu.make_async_remote_copy(
                        src_ref=recv_state_ref.exit_send.at[j],
                        dst_ref=recv_state_ref.exit_recv.at[s],
                        send_sem=recv_state_ref.exit_send_sem,
                        recv_sem=recv_state_ref.exit_recv_sem,
                        device_id={axis_name: peer_d},
                    ).start()

    # Pass weights as SMEM (tiny [bps, k] f32) by tagging via a direct pallas_call
    # or bitcast to uint32 in SMEM so _block_spec_from_array places it in SMEM cleanly.
    weights_u32 = jax.lax.bitcast_convert_type(weights.astype(jnp.float32), jnp.uint32)

    def kernel_u32(
        a2a_ref: Any,
        weights_u32_ref: Any,
        scale_ref: Any,
        tp_meta_ref: Any,
        recv_state_ref: ReceiveState,
        *,
        rows_v: Any,
        scale_v: Any,
        out_v: Any,
        local_sem: Any,
        store_sem: Any,
    ) -> None:
        my_m = tp_meta_ref[0, 0]
        pltpu.make_async_copy(src_ref=a2a_ref, dst_ref=rows_v, sem=local_sem).start()
        if apply_norm:
            pltpu.make_async_copy(
                src_ref=scale_ref, dst_ref=scale_v, sem=local_sem
            ).start()
        pltpu.make_async_copy(src_ref=a2a_ref, dst_ref=rows_v, sem=local_sem).wait()
        if apply_norm:
            pltpu.make_async_copy(
                src_ref=scale_ref, dst_ref=scale_v, sem=local_sem
            ).wait()

        inv_l = 1.0 / float(align * dpa)
        for j in range(bps):
            acc = jnp.zeros((align, dpa), jnp.float32)
            for i in range(k):
                w_ji = jax.lax.bitcast_convert_type(weights_u32_ref[j, i], jnp.float32)
                acc = acc + w_ji * rows_v[i * bps + j].astype(jnp.float32)
            r16 = acc.astype(a2a_ref.dtype)
            if apply_norm:
                xf = r16.astype(jnp.float32)
                var = jnp.sum(xf * xf) * inv_l
                out_v[j] = (
                    xf
                    * jax.lax.rsqrt(var + epsilon)
                    * scale_v[...].astype(jnp.float32)
                ).astype(a2a_ref.dtype)
            else:
                out_v[j] = r16

        pltpu.make_async_copy(
            src_ref=out_v, dst_ref=recv_state_ref.exit_send, sem=store_sem
        ).start()
        pltpu.make_async_copy(
            src_ref=out_v, dst_ref=recv_state_ref.exit_send, sem=store_sem
        ).wait()

        for j in range(bps):
            s = my_m * bps + j

            @pl.when(s < rows_per_group)
            def _(j: int = j, s: Any = s) -> None:
                for p in range(tp_size):
                    peer_d = tp_meta_ref[0, 1 + p]
                    pltpu.make_async_remote_copy(
                        src_ref=recv_state_ref.exit_send.at[j],
                        dst_ref=recv_state_ref.exit_recv.at[s],
                        send_sem=recv_state_ref.exit_send_sem,
                        recv_sem=recv_state_ref.exit_recv_sem,
                        device_id={axis_name: peer_d},
                    ).start()

    del kernel
    with xla_metadata.set_xla_metadata(
        async_type="collective-start",
        latency_metadata="300000",
    ):
        res = _call_kernel(
            kernel_u32,
            args=(a2a_t, weights_u32, scale_arg, tp_meta),
            inout=(recv_state,),
            scoped=dict(
                rows_v=pltpu.VMEM((kbps, align, dpa), a2a_t.dtype),
                scale_v=pltpu.VMEM((align, dpa), scale_arg.dtype),
                out_v=pltpu.VMEM((bps, align, dpa), a2a_t.dtype),
                local_sem=pltpu.SemaphoreType.DMA,
                store_sem=pltpu.SemaphoreType.DMA,
            ),
            compiler_params=pltpu.CompilerParams(collective_id=_FORWARD_COLLECTIVE_ID),
            vmem_recv_trays=recv_trays_vmem,
            name="kiloblox_exit_fold_combine_send",
        )
    return res[0]


def _exit_fold_finish(
    recv_state: ReceiveState,
    tp_meta: jax.Array,
    *,
    rows_per_group: int,
    bps: int,
    tp_size: int,
    recv_trays_vmem: bool,
) -> jax.Array:
    def kernel(
        tp_meta_ref: Any,
        recv_state_ref: ReceiveState,
        out_ref: Any,
        *,
        out_sem: Any,
    ) -> None:
        my_m = tp_meta_ref[0, 0]
        # (0) Wait for all rows_per_group combined+normed rows to land.
        pltpu.make_async_copy(
            src_ref=recv_state_ref.exit_recv.at[pl.ds(0, rows_per_group)],
            dst_ref=recv_state_ref.exit_recv.at[pl.ds(0, rows_per_group)],
            sem=recv_state_ref.exit_recv_sem,
        ).wait()

        # (1) Drain own broadcast sends.
        n_real = jnp.clip(rows_per_group - my_m * bps, 0, bps)
        for _ in range(tp_size):
            pltpu.make_async_copy(
                src_ref=recv_state_ref.exit_send.at[pl.ds(0, n_real)],
                dst_ref=recv_state_ref.exit_send.at[pl.ds(0, n_real)],
                sem=recv_state_ref.exit_send_sem,
            ).wait()

        # (2) Emit exit rows into output buffer.
        pltpu.make_async_copy(
            src_ref=recv_state_ref.exit_recv.at[pl.ds(0, rows_per_group)],
            dst_ref=out_ref,
            sem=out_sem,
        ).start()
        pltpu.make_async_copy(
            src_ref=recv_state_ref.exit_recv.at[pl.ds(0, rows_per_group)],
            dst_ref=out_ref,
            sem=out_sem,
        ).wait()

    exit_recv = recv_state.exit_recv
    out_spec = jax.ShapeDtypeStruct(
        (rows_per_group, *exit_recv.shape[1:]), exit_recv.dtype
    )
    with xla_metadata.set_xla_metadata(
        async_type="collective-done",
        latency_metadata="300000",
    ):
        res = _call_kernel(
            kernel,
            args=(tp_meta,),
            inout=(recv_state,),
            output=(out_spec,),
            scoped=dict(out_sem=pltpu.SemaphoreType.DMA),
            compiler_params=pltpu.CompilerParams(collective_id=_FORWARD_COLLECTIVE_ID),
            vmem_recv_trays=recv_trays_vmem,
            name="kiloblox_exit_fold_finish",
        )
    return res[1]


def make_kiloblox_ep_moe_local_fn(
    *,
    ep_size: int,
    tp_size: int,
    e_local: int,
    topk: int,
    activation: str,
    rhs_quant_dtype: Any,
    mesh_expert_order: tuple[int, ...] | None,
    tp_replica_groups: tuple[tuple[int, ...], ...],
    apply_norm: bool,
    rms_norm_eps: float,
    allow_recv_trays_vmem: bool = False,
    axis_name: str = EP_AXIS_NAME,
    expert_compute_fn: Callable[..., jax.Array] | None = None,
) -> Callable[..., jax.Array]:
    """Build the per-shard SPMD body for ``jax.shard_map``."""
    num_experts = ep_size * e_local

    def _default_expert_compute(
        recv_x: jax.Array,
        w1_l: jax.Array,
        w2_l: jax.Array,
        w1_scale_l: jax.Array,
        w2_scale_l: jax.Array,
        group_sizes: jax.Array,
    ) -> jax.Array:
        if w1_scale_l.ndim == 3:
            w1_scale_l = jnp.expand_dims(w1_scale_l, 2)
        if w2_scale_l.ndim == 3:
            w2_scale_l = jnp.expand_dims(w2_scale_l, 2)
        hidden_size = recv_x.shape[1]
        packing_factor = get_packing_factor(w1_l.dtype, rhs_quant_dtype)
        padded_hidden_size = w1_l.shape[1] * packing_factor
        if padded_hidden_size > hidden_size:
            recv_x = jnp.pad(recv_x, ((0, 0), (0, padded_hidden_size - hidden_size)))
        group_offset = jnp.array([0], dtype=jnp.int32)
        gmm1_res = gmm_wrapper(
            recv_x,
            w1_l,
            w1_scale_l,
            None,
            group_sizes,
            group_offset,
            zero_initialize=False,
            fuse_act=activation,
            rhs_quant_dtype=rhs_quant_dtype,
        )
        w2_pack = get_packing_factor(w2_l.dtype, rhs_quant_dtype)
        gmm1_res = gmm1_res[:, : w2_l.shape[1] * w2_pack]
        gmm2_res = gmm_wrapper(
            gmm1_res,
            w2_l,
            w2_scale_l,
            None,
            group_sizes,
            group_offset,
            zero_initialize=False,
            preferred_element_type=recv_x.dtype,
            rhs_quant_dtype=rhs_quant_dtype,
        )
        return gmm2_res[:, :hidden_size]

    compute_fn = expert_compute_fn or _default_expert_compute

    def local_fn(
        x_dp: jax.Array,  # [rows_per_group, hidden] replicated across TP group
        weights_dp: jax.Array,  # [rows_per_group, topk] f32
        ids_dp: jax.Array,  # [rows_per_group, topk] i32
        w1_l: jax.Array,
        w2_l: jax.Array,
        w1_scale_l: jax.Array,
        w2_scale_l: jax.Array,
        norm_scale: jax.Array,  # [hidden] (ignored when apply_norm=False)
        tp_meta: jax.Array,  # [1, tp_size + 1] int32
    ) -> jax.Array:
        rows_per_group, hidden = x_dp.shape
        assert hidden % _ALIGNMENT == 0, f"hidden={hidden} must be divisible by 8"
        dpa = hidden // _ALIGNMENT
        bps = (rows_per_group + tp_size - 1) // tp_size
        padded_rows = tp_size * bps

        # Static live-source set: only shards whose slot range starts < rows_per_group
        # can ever carry a real token.
        live_slots = min(tp_size, (rows_per_group + bps - 1) // bps)
        live_sources = tuple(
            sorted(
                grp[slot_idx]
                for grp in tp_replica_groups
                for slot_idx in range(live_slots)
            )
        )
        if not live_sources:
            live_sources = tuple(range(ep_size))

        # Auto-select VMEM trays when both forward & transpose trays fit comfortably.
        tray_bytes = (
            2
            * ep_size
            * e_local
            * bps
            * hidden
            * jnp.dtype(x_dp.dtype).itemsize
        )
        recv_trays_vmem = allow_recv_trays_vmem and tray_bytes <= _MAX_VMEM_TRAYS_BYTES

        # Slice this TP shard's own [bps, ...] slots locally (zero collectives).
        my_tp_slot = tp_meta[0, 0]
        if padded_rows > rows_per_group:
            pad_n = padded_rows - rows_per_group
            x_pad = jnp.pad(x_dp, ((0, pad_n), (0, 0)))
            w_pad = jnp.pad(weights_dp.astype(jnp.float32), ((0, pad_n), (0, 0)))
            i_pad = jnp.pad(
                ids_dp.astype(jnp.int32),
                ((0, pad_n), (0, 0)),
                constant_values=num_experts,
            )
        else:
            x_pad = x_dp
            w_pad = weights_dp.astype(jnp.float32)
            i_pad = ids_dp.astype(jnp.int32)

        slot_start = my_tp_slot * bps
        x_shard = jax.lax.dynamic_slice_in_dim(x_pad, slot_start, bps, axis=0)
        w_shard = jax.lax.dynamic_slice_in_dim(w_pad, slot_start, bps, axis=0)
        i_shard = jax.lax.dynamic_slice_in_dim(i_pad, slot_start, bps, axis=0)

        # Relabel logical expert IDs into mesh order and mask padded/zero-weight
        # assignments to sentinel `num_experts` so they generate zero DMAs.
        slot_ids = slot_start + jnp.arange(bps, dtype=jnp.int32)
        valid = (
            (slot_ids[:, None] < rows_per_group)
            & (w_shard != 0.0)
            & (i_shard >= 0)
            & (i_shard < num_experts)
        )
        safe_ids = jnp.where(valid, i_shard, 0)
        mapped_ids = _relabel_expert_ids_to_mesh_order(
            safe_ids,
            g_local=e_local,
            mesh_ep_ranks=mesh_expert_order,
        )
        choices = jnp.where(valid, mapped_ids, num_experts).astype(jnp.uint32)
        w_shard = jnp.where(valid, w_shard, 0.0)
        # Ensure padded/inactive rows hold finite zeros so sentinel rows in a2a_t
        # always multiply cleanly with zero weights (never 0 * NaN).
        has_valid_route = jnp.any(valid, axis=1, keepdims=True)
        x_shard = jnp.where(has_valid_route, x_shard, jnp.zeros_like(x_shard))

        # K-major broadcast + HBM pin (in-flight sends read xb until finish drain).
        xb = _pin_hbm(
            jax.lax.broadcast(x_shard, [topk]).reshape(topk * bps, _ALIGNMENT, dpa)
        )
        raveled_choices = choices.swapaxes(0, 1).ravel()

        recv_state = _global_barrier_and_allocate(
            xb,
            bps=bps,
            groups_per_device=e_local,
            rows_per_group=rows_per_group,
            axis_name=axis_name,
            recv_trays_vmem=recv_trays_vmem,
        )
        recv_state, received_sources = _start_forward_a2a(
            xb,
            raveled_choices,
            recv_state,
            bps=bps,
            groups_per_device=e_local,
            axis_name=axis_name,
            recv_trays_vmem=recv_trays_vmem,
            plan_sources=live_sources,
        )
        recv_state = dataclasses.replace(recv_state, count_recv=None)
        recv_state, packed = _collect_all_groups(
            recv_state,
            received_sources,
            bps=bps,
            groups_per_device=e_local,
            axis_name=axis_name,
            recv_trays_vmem=recv_trays_vmem,
        )

        group_sizes = received_sources.group_sizes.astype(jnp.int32)
        total_rows = jnp.sum(group_sizes).reshape(1)
        slot_zero = jnp.zeros((1,), jnp.int32)

        rows = _reshape_slice(
            packed,
            ragged_size=total_rows,
            pack_into=None,
            buffer_idx=slot_zero,
            packing_dim=_ALIGNMENT,
            memory_space=pltpu.HBM,
        )
        out_rows = compute_fn(
            rows, w1_l, w2_l, w1_scale_l, w2_scale_l, group_sizes
        )
        packed = _reshape_slice(
            out_rows,
            ragged_size=total_rows,
            pack_into=packed,
            buffer_idx=slot_zero,
            packing_dim=_ALIGNMENT,
            memory_space=pltpu.HBM,
        )

        recv_state, packed, xb = _send_merged(
            recv_state,
            received_sources,
            packed,
            xb,
            groups_per_device=e_local,
            axis_name=axis_name,
            recv_trays_vmem=recv_trays_vmem,
        )
        recv_state, a2a_t = _finish_merged(
            recv_state,
            received_sources,
            packed,
            xb,
            raveled_choices,
            groups_per_device=e_local,
            axis_name=axis_name,
            recv_trays_vmem=recv_trays_vmem,
        )

        scale_tiled = (
            norm_scale.reshape(_ALIGNMENT, dpa) if apply_norm else None
        )
        recv_state = _exit_fold_combine_send(
            recv_state,
            a2a_t,
            w_shard,
            scale_tiled,
            tp_meta,
            rows_per_group=rows_per_group,
            tp_size=tp_size,
            epsilon=rms_norm_eps,
            axis_name=axis_name,
            recv_trays_vmem=recv_trays_vmem,
        )
        exit_rows = _exit_fold_finish(
            recv_state,
            tp_meta,
            rows_per_group=rows_per_group,
            bps=bps,
            tp_size=tp_size,
            recv_trays_vmem=recv_trays_vmem,
        )
        return exit_rows.reshape(rows_per_group, hidden)

    return local_fn


def _get_tp_meta_buffer(
    device: torch.device, tp_meta_vals: tuple[int, ...]
) -> torch.Tensor:
    key = (device, tp_meta_vals)
    buf = _TP_META_BUFFERS.get(key)
    if buf is None:
        buf = torch.tensor([list(tp_meta_vals)], dtype=torch.int32, device=device)
        _TP_META_BUFFERS[key] = buf
    return buf


def prebuild_kiloblox_ep_moe(
    layer: Any,
    *,
    activation: str,
    rhs_quant_dtype: Any,
    apply_norm: bool,
    rms_norm_eps: float,
) -> Any | None:
    """Build and cache the Kiloblox P2P decode EP MoE op at weight load time."""
    if not envs.TPU_K3_MOE_KILOBLOX_DECODE:
        return None
    parallel_cfg = layer.moe_config.moe_parallel_config
    if not parallel_cfg.use_ep:
        return None
    if int(parallel_cfg.tp_size) != 1:
        logger.warning_once(
            "Kiloblox EP MoE not engaged: requires moe_tp_size=1, got %d.",
            int(parallel_cfg.tp_size),
        )
        return None
    mesh = build_ep_mesh()
    if mesh is None:
        return None
    ep_size = int(mesh.shape[EP_AXIS_NAME])
    e_local = int(layer.w13_weight.shape[0])
    if int(layer.global_num_experts) != ep_size * e_local:
        logger.warning_once(
            "Kiloblox EP MoE not engaged: global_num_experts=%d != ep=%d * e_local=%d.",
            int(layer.global_num_experts),
            ep_size,
            e_local,
        )
        return None
    mesh_idx = ep_mesh_index()
    if mesh_idx is None:
        return None
    groups = ep_token_replica_groups(is_sequence_parallel=False)
    my_group: tuple[int, ...] | None = None
    for grp in groups:
        if mesh_idx in grp:
            my_group = grp
            break
    if my_group is None:
        return None
    tp_size = len(my_group)
    my_tp_slot = my_group.index(mesh_idx)
    tp_meta_vals = (my_tp_slot, *my_group)
    tp_meta_buf = _get_tp_meta_buffer(layer.w13_weight.device, tp_meta_vals)

    order = ep_rank_order()
    mesh_expert_order = (
        None if order is None or tuple(order) == tuple(range(ep_size)) else tuple(order)
    )
    topk = int(layer.moe_config.experts_per_token)
    allow_vmem_trays = bool(envs.TPU_K3_MOE_KILOBLOX_RECV_TRAYS_VMEM)

    key = (
        tuple(int(d.id) for d in mesh.devices.flat),
        ep_size,
        tp_size,
        e_local,
        topk,
        activation,
        rhs_quant_dtype,
        mesh_expert_order,
        groups,
        apply_norm,
        float(rms_norm_eps),
        allow_vmem_trays,
    )
    cached = _OPS.get(key)
    if cached is not None:
        return (cached, tp_meta_buf, apply_norm)

    local_fn = make_kiloblox_ep_moe_local_fn(
        ep_size=ep_size,
        tp_size=tp_size,
        e_local=e_local,
        topk=topk,
        activation=activation,
        rhs_quant_dtype=rhs_quant_dtype,
        mesh_expert_order=mesh_expert_order,
        tp_replica_groups=groups,
        apply_norm=apply_norm,
        rms_norm_eps=rms_norm_eps,
        allow_recv_trays_vmem=allow_vmem_trays,
    )
    in_specs = (
        P(EP_AXIS_NAME, None),
        P(EP_AXIS_NAME, None),
        P(EP_AXIS_NAME, None),
        P(EP_AXIS_NAME),
        P(EP_AXIS_NAME),
        P(EP_AXIS_NAME),
        P(EP_AXIS_NAME),
        P(),
        P(EP_AXIS_NAME, None),
    )
    out_spec = P(EP_AXIS_NAME, None)

    def _spmd_moe(
        latent: jax.Array,
        weights: jax.Array,
        ids: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        norm_scale: jax.Array,
        tp_meta: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            local_fn,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_spec,
            check_vma=False,
        )(latent, weights, ids, w1, w2, w1_scale, w2_scale, norm_scale, tp_meta)

    op_name = (
        "pallas::kimi_kiloblox_ep_moe"
        if not _OPS
        else f"pallas::kimi_kiloblox_ep_moe_{len(_OPS)}"
    )
    op = jax_op(
        op_name,
        _spmd_moe,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=(out_spec,),
    )
    op.register_fake(lambda latent, *_args: torch.empty_like(latent))
    _OPS[key] = op
    logger.info_once(
        "Kiloblox EP MoE armed | ep=%d tp=%d e_local=%d topk=%d act=%s "
        "fused_norm=%s vmem_trays=%s",
        ep_size,
        tp_size,
        e_local,
        topk,
        activation,
        apply_norm,
        allow_vmem_trays,
    )
    return (op, tp_meta_buf, apply_norm)


def kiloblox_ep_moe_supported(owner: Any) -> bool:
    return getattr(owner, KILOBLOX_EP_MOE_OP_ATTR, None) is not None


def run_kiloblox_ep_moe(
    owner: Any,
    layer: Any,
    latent: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    norm_weight: torch.Tensor | None,
) -> tuple[torch.Tensor, bool]:
    """Execute Kiloblox P2P EP MoE + fused exit-fold combine/norm/TP-broadcast.

    Returns ``(output, norm_applied)``.
    """
    op, tp_meta_buf, apply_norm = getattr(owner, KILOBLOX_EP_MOE_OP_ATTR)
    topk_ids = topk_ids.to(torch.int32)
    topk_weights = topk_weights.to(torch.float32)
    scale_t = (
        norm_weight
        if norm_weight is not None
        else torch.ones((latent.shape[-1],), dtype=latent.dtype, device=latent.device)
    )
    out = op(
        latent,
        topk_weights,
        topk_ids,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale,
        layer.w2_weight_scale,
        scale_t,
        tp_meta_buf,
    )
    return out, apply_norm
