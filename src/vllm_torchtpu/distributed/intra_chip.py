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
"""A process group spanning the cores of one physical chip.

Collectives over this group stay on-package, so they are far cheaper than the
same collective over the full TP group. That makes it worth sharding a weight
across a chip's cores even when the resulting exchange happens every layer:
the halved HBM read beats the added on-chip hop.

The group is deliberately separate from vLLM's TP group and from
:mod:`vllm_torchtpu.layers.adapter.moe_hierarchical`, which only rewrites the
*numbers* in ``FusedMoEParallelConfig`` and keeps reducing over all of TP.
"""

from __future__ import annotations

import collections

from vllm_torchtpu.distributed.chip_topology import get_chip_topology
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_group = None
_initialized = False
_subgroups: dict[int, object] = {}
_tp_hamiltonian_ring_group = None
_tp_hamiltonian_ring_initialized = False


def _chip_rank_groups() -> list[list[int]] | None:
    """Global ranks grouped by the chip they sit on, or ``None`` if unusable.

    Returns ``None`` rather than raising whenever the grouping cannot be
    trusted; every caller's fallback is to leave the weight replicated, which
    is always correct.
    """
    topology = get_chip_topology()
    if topology is None:
        return None
    if topology.cores_per_chip < 2:
        logger.warning(
            "Only %d core(s) per chip; nothing to split within a chip.",
            topology.cores_per_chip,
        )
        return None

    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return None

    return _group_ranks_by_chip(topology, _rank_to_device())


def _rank_to_device() -> dict[int, int]:
    """Global rank -> the TPU device id it runs on. Collective over the world.

    Global rank need not follow the runtime's device order: under DP each
    engine's workers are placed separately (Ray hands out whole chips in any
    order), so each rank reports its own device.
    """
    from vllm.distributed.parallel_state import get_world_group

    from vllm_torchtpu.distributed.mesh_utils import (
        _collect_rank_to_device_id,
        _get_current_global_rank,
        _get_tpu_global_device_id,
    )

    return _collect_rank_to_device_id(
        get_world_group(), _get_current_global_rank(), _get_tpu_global_device_id()
    )


def _group_ranks_by_chip(
    topology, rank_to_device: dict[int, int]
) -> list[list[int]] | None:
    """Ranks grouped by the chip their device sits on, or ``None`` if unusable."""
    chip_of_device = {d: chip for chip, ids in enumerate(topology.chips) for d in ids}
    # One rank per device of the topology, no more and no fewer.
    if sorted(rank_to_device.values()) != sorted(chip_of_device):
        logger.warning(
            "Ranks run on devices %s, not exactly the devices of %s; refusing to "
            "guess the intra-chip grouping.",
            sorted(rank_to_device.values()),
            topology.describe(),
        )
        return None

    by_chip: dict[int, list[int]] = collections.defaultdict(list)
    for rank, device in rank_to_device.items():
        by_chip[chip_of_device[device]].append(rank)

    groups = [sorted(by_chip[chip]) for chip in sorted(by_chip)]
    sizes = {len(g) for g in groups}
    if sizes != {topology.cores_per_chip}:
        logger.warning("Chip groups are ragged (%s); not usable.", sorted(sizes))
        return None
    return groups


def get_intra_chip_group():
    """The ``GroupCoordinator`` over this rank's chip, or ``None``.

    Built once, on first call. Every rank must reach this at the same point in
    model construction -- creating a process group is collective -- which holds
    because all ranks build the same layers in the same order.
    """
    global _group, _initialized
    if _initialized:
        return _group
    _initialized = True

    groups = _chip_rank_groups()
    if groups is None:
        return None

    import torch.distributed as dist
    from vllm.distributed.parallel_state import (
        get_world_group,
        init_model_parallel_group,
    )

    world = get_world_group()
    backend = dist.get_backend(world.device_group)
    _group = init_model_parallel_group(
        groups,
        world.local_rank,
        backend,
        group_name="intra_chip",
    )
    logger.info(
        "Intra-chip group ready: %d chip(s) x %d core(s), this rank is "
        "%d/%d within its chip; rank groups %s.",
        len(groups),
        len(groups[0]),
        _group.rank_in_group,
        _group.world_size,
        groups,
    )
    return _group


def _contiguous_tp_subgroup_ranks(subgroup_size: int) -> list[list[int]] | None:
    """Partition world ranks into contiguous ``subgroup_size`` TP slices."""
    if subgroup_size < 2:
        return None

    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return None

    from vllm.distributed.parallel_state import get_tp_group, get_world_group

    world = get_world_group()
    tp = get_tp_group()
    if tp.world_size < subgroup_size or tp.world_size % subgroup_size != 0:
        logger.warning(
            "TP world_size %d does not divide evenly into subgroups of %d.",
            tp.world_size,
            subgroup_size,
        )
        return None
    if world.world_size % subgroup_size != 0:
        logger.warning(
            "World size %d is not a multiple of subgroup_size %d.",
            world.world_size,
            subgroup_size,
        )
        return None

    tp_ranks = [int(r) for r in tp.ranks]
    tp_start = tp_ranks[0]
    if tp_start % subgroup_size != 0 or tp_ranks != list(
        range(tp_start, tp_start + tp.world_size)
    ):
        logger.warning(
            "TP group ranks %s are not a contiguous %d-aligned block; refusing "
            "to build latent projection subgroups.",
            tp_ranks,
            subgroup_size,
        )
        return None

    world_ranks = [int(r) for r in world.ranks]
    if world_ranks != list(range(world.world_size)):
        logger.warning(
            "World ranks %s are not 0..%d; refusing to build subgroups.",
            world_ranks,
            world.world_size - 1,
        )
        return None

    return [
        list(range(start, start + subgroup_size))
        for start in range(0, world.world_size, subgroup_size)
    ]


def get_tp_subgroup(subgroup_size: int):
    """Contiguous ``GroupCoordinator`` of width ``subgroup_size`` inside TP."""
    if subgroup_size in _subgroups:
        return _subgroups[subgroup_size]

    # When the requested subgroup spans the entire TP group, reuse the TP
    # GroupCoordinator directly so identity checks (`down_group is shared_group`)
    # match and we avoid duplicating collectives or process groups.
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        from vllm.distributed.parallel_state import get_tp_group

        tp = get_tp_group()
        if int(tp.world_size) == subgroup_size:
            ring = get_tp_hamiltonian_ring_group()
            chosen = ring if ring is not None else tp
            _subgroups[subgroup_size] = chosen
            return chosen

    groups = _contiguous_tp_subgroup_ranks(subgroup_size)
    if groups is None:
        _subgroups[subgroup_size] = None
        return None

    import torch.distributed as dist
    from vllm.distributed.parallel_state import (
        get_world_group,
        init_model_parallel_group,
    )

    world = get_world_group()
    backend = dist.get_backend(world.device_group)
    group = init_model_parallel_group(
        groups,
        world.local_rank,
        backend,
        group_name=f"tp_sub_{subgroup_size}",
    )
    _subgroups[subgroup_size] = group
    logger.info(
        "TP subgroup ready: %d group(s) x %d rank(s), this rank is %d/%d.",
        len(groups),
        subgroup_size,
        group.rank_in_group,
        group.world_size,
    )
    return group


def _build_2d_hamiltonian_cycle(
    coords_by_rank: dict[int, tuple[int, ...]],
) -> list[int] | None:
    """Order ranks on a 2D TPU sub-grid into a closed 1-hop Hamiltonian cycle.

    On a 4x4 (or 8x2, 2x8, 1x16) physical TPU sub-grid, Z-ordered host-major
    TP rank numbering introduces 2-hop jumps inside each 2x2 host and across
    host boundaries, preventing XLA from lowering 16-way reduce-scatter to a
    full-bandwidth bidirectional 1-hop ring (~83 GB/s vs ~145 GB/s on TPU v6e).
    Ordering the ProcessGroup along a closed 1-hop Hamiltonian cycle with
    ``sort_ranks=False`` unlocks full bidirectional ring bandwidth bit-exact.
    """
    n = len(coords_by_rank)
    if n < 2:
        return None
    coord_lens = {len(c) for c in coords_by_rank.values()}
    if len(coord_lens) != 1:
        return None
    ndim = next(iter(coord_lens))
    if ndim < 2:
        return None
    if ndim > 2:
        z_vals = {c[2:] for c in coords_by_rank.values()}
        if len(z_vals) != 1:
            return None

    xs = sorted({c[0] for c in coords_by_rank.values()})
    ys = sorted({c[1] for c in coords_by_rank.values()})
    w, h = len(xs), len(ys)
    if w * h != n:
        return None
    # Verify contiguous unit-spaced grid along each axis.
    if any(xs[i + 1] - xs[i] != 1 for i in range(w - 1)):
        return None
    if any(ys[i + 1] - ys[i] != 1 for i in range(h - 1)):
        return None

    x_to_i = {x: i for i, x in enumerate(xs)}
    y_to_i = {y: i for i, y in enumerate(ys)}
    grid: dict[tuple[int, int], int] = {}
    for rank, c in coords_by_rank.items():
        pt = (x_to_i[c[0]], y_to_i[c[1]])
        if pt in grid:
            return None
        grid[pt] = int(rank)

    if w == 1:
        return [grid[(0, ly)] for ly in range(h)]
    if h == 1:
        return [grid[(lx, 0)] for lx in range(w)]

    swapped = False
    if w % 2 == 0:
        cw, ch = w, h
    elif h % 2 == 0:
        cw, ch = h, w
        swapped = True
    else:
        return None

    # Closed 1-hop Hamiltonian cycle on cw x ch with cw even and ch >= 2:
    # Top row left-to-right (0,0)..(cw-1,0), then snake down/up across columns
    # x = cw-1 .. 0 over rows y = 1 .. ch-1, ending at (0,1) -> (0,0).
    pts: list[tuple[int, int]] = [(lx, 0) for lx in range(cw)]
    for col_step, lx in enumerate(range(cw - 1, -1, -1)):
        ys_col = range(1, ch) if (col_step % 2 == 0) else range(ch - 1, 0, -1)
        for ly in ys_col:
            pts.append((lx, ly))
    if swapped:
        pts = [(ly, lx) for (lx, ly) in pts]

    if len(pts) != n or len(set(pts)) != n:
        return None
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        if abs(ax - bx) + abs(ay - by) != 1:
            return None
    return [grid[pt] for pt in pts]


def _get_local_tpu_coords() -> tuple[int, ...] | None:
    try:
        from torch_tpu._internal.distributed import tpu_distributed

        coords = tpu_distributed.local_device_coords()
        if coords is not None:
            return tuple(int(c) for c in coords)
    except Exception:  # noqa: BLE001
        pass
    try:
        import jax

        ldevs = jax.local_devices()
        if ldevs and getattr(ldevs[0], "coords", None) is not None:
            return tuple(int(c) for c in ldevs[0].coords)
    except Exception:  # noqa: BLE001
        pass
    return None


class _HamiltonianRingGroup:
    """GroupCoordinator-compatible TPU collective group ordered on a 1-hop ring."""

    def __init__(
        self,
        device_group,
        cpu_group,
        ranks: list[int],
        rank_in_group: int,
    ) -> None:
        self.device_group = device_group
        self.cpu_group = cpu_group
        self.ranks = tuple(int(r) for r in ranks)
        self.world_size = len(self.ranks)
        self.rank_in_group = int(rank_in_group)

    def all_gather(self, input_, dim: int = -1):
        import os

        import torch
        import torch.distributed._functional_collectives as funcol

        if self.world_size <= 1 or self.device_group is None:
            return input_
        if dim < 0:
            dim += input_.dim()
        if (
            dim != 0
            and os.environ.get("TPU_NATIVE_DIM_COLLECTIVES", "1") != "0"
            and input_.ndim >= 2
            and input_.shape[0]
            >= int(
                os.environ.get("TPU_NATIVE_DIM_COLLECTIVES_MIN_TOKENS", "512") or "512"
            )
        ):
            tpu_ops = getattr(getattr(torch, "tpu", None), "ops", None)
            if tpu_ops is not None and hasattr(tpu_ops, "all_gather_dim"):
                return tpu_ops.all_gather_dim(
                    input_.contiguous(), dim, self.device_group
                )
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

    def reduce_scatter(self, input_, dim: int = -1):
        import os

        import torch
        import torch.distributed._functional_collectives as funcol

        if self.world_size <= 1 or self.device_group is None:
            return input_
        if dim < 0:
            dim += input_.dim()
        if (
            dim != 0
            and os.environ.get("TPU_NATIVE_DIM_REDUCE_SCATTER", "0") == "1"
            and input_.ndim >= 2
            and input_.shape[0]
            >= int(
                os.environ.get("TPU_NATIVE_DIM_COLLECTIVES_MIN_TOKENS", "512") or "512"
            )
        ):
            tpu_ops = getattr(getattr(torch, "tpu", None), "ops", None)
            if tpu_ops is not None and hasattr(tpu_ops, "reduce_scatter_dim"):
                return tpu_ops.reduce_scatter_dim(
                    input_.contiguous(), dim, self.device_group, reduce_op="sum"
                )
        input_tensor = (
            input_.contiguous() if dim == 0 else input_.movedim(dim, 0).contiguous()
        )
        out = funcol.reduce_scatter_single(input_tensor, "sum", 0, self.device_group)
        if isinstance(out, funcol.AsyncCollectiveTensor):
            out = out.wait()
        return out if dim == 0 else out.movedim(0, dim).contiguous()

    def all_reduce(self, input_):
        import torch.distributed._functional_collectives as funcol

        if self.world_size <= 1 or self.device_group is None:
            return input_
        out = funcol.all_reduce(input_.contiguous(), "sum", self.device_group)
        if isinstance(out, funcol.AsyncCollectiveTensor):
            out = out.wait()
        return out


def get_tp_hamiltonian_ring_group_cached():
    """Return the cached Hamiltonian ring TP group without running collectives."""
    return _tp_hamiltonian_ring_group


def get_tp_hamiltonian_ring_group():
    """Build (once, collectively) a 1-hop Hamiltonian ring group over TP ranks.

    Gated by ``TPU_K3_HAMILTONIAN_RS=1``. Must be called by every rank in the
    world at model init time (outside ``torch.compile``) before first use.
    """
    global _tp_hamiltonian_ring_group, _tp_hamiltonian_ring_initialized
    if _tp_hamiltonian_ring_initialized:
        return _tp_hamiltonian_ring_group

    import os

    if os.environ.get("TPU_K3_HAMILTONIAN_RS", "0") != "1":
        _tp_hamiltonian_ring_initialized = True
        return None

    import torch
    import torch.distributed as dist

    if torch.compiler.is_compiling():
        return _tp_hamiltonian_ring_group
    if not (dist.is_available() and dist.is_initialized()):
        _tp_hamiltonian_ring_initialized = True
        return None

    _tp_hamiltonian_ring_initialized = True
    from vllm.distributed.parallel_state import get_tp_group, get_world_group

    world = get_world_group()
    tp = get_tp_group()
    if tp is None or int(tp.world_size) <= 2:
        return None

    my_rank = int(dist.get_rank())
    my_tp_ranks = tuple(int(r) for r in tp.ranks)
    my_coords = _get_local_tpu_coords()
    gathered: list = [None] * int(world.world_size)
    dist.all_gather_object(
        gathered, (my_rank, my_tp_ranks, my_coords), group=world.cpu_group
    )
    if any(item is None or item[2] is None for item in gathered):
        logger.warning(
            "TPU_K3_HAMILTONIAN_RS=1: missing TPU coords on at least one rank; "
            "falling back to default TP group."
        )
        return None

    rank_coords: dict[int, tuple[int, ...]] = {}
    unique_tp_groups: dict[tuple[int, ...], list[int]] = {}
    for rank, tp_ranks, coords in gathered:
        rank_coords[int(rank)] = tuple(int(c) for c in coords)
        key = tuple(sorted(int(r) for r in tp_ranks))
        unique_tp_groups[key] = list(key)

    ring_groups: list[list[int]] = []
    for key in sorted(unique_tp_groups):
        coords_sub = {r: rank_coords[r] for r in unique_tp_groups[key]}
        cycle = _build_2d_hamiltonian_cycle(coords_sub)
        if cycle is None:
            logger.warning(
                "TPU_K3_HAMILTONIAN_RS=1: TP group %s coords %s do not form an "
                "even 2D sub-grid; falling back to default TP group.",
                key,
                coords_sub,
            )
            return None
        ring_groups.append(cycle)

    my_pg = None
    my_ring: list[int] | None = None
    for cycle in ring_groups:
        pg = dist.new_group(cycle, sort_ranks=False)
        if my_rank in cycle:
            my_pg = pg
            my_ring = cycle

    if my_pg is None or my_ring is None:
        return None

    ring_group = _HamiltonianRingGroup(
        device_group=my_pg,
        cpu_group=tp.cpu_group,
        ranks=my_ring,
        rank_in_group=my_ring.index(my_rank),
    )
    _tp_hamiltonian_ring_group = ring_group
    if ring_group.rank_in_group == 0:
        logger.info(
            "TPU_K3_HAMILTONIAN_RS=1: built 1-hop Hamiltonian ring TP group "
            "world_size=%d ring_ranks=%s coords=%s",
            ring_group.world_size,
            my_ring,
            [rank_coords[r][:2] for r in my_ring],
        )
    return ring_group
