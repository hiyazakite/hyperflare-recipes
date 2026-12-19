# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stage prefilling requests' host-resident KV pages into device pages before attention.

With a two-tier KV cache, page ids below the device page count are backed by VRAM and
the rest by host memory that the GPU reads in place over PCIe. Sparse prefill attention
selects about two thousand history positions for every query row, so a chunk whose
history lies in host memory reads the same rows across PCIe once per query that selects
them, in small scattered transfers.

Staging copies each host-resident page of the step's prefilling requests into a declared
staging page range once per layer, in whole pages, and gives attention a page table whose
host-resident entries point at the staged copies. Helios maps one device buffer per
staging arena over that range of every plane the arena names, so one layer's staged pages
are overwritten by the next layer's, after that layer's attention has completed on the
same stream. Pages beyond the staging capacity keep their host page ids and are read in
place, so capacity affects speed, never results.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.triton import launch_triton, prepare_triton

# Words per copy iteration: 4 KiB of int32 words.
_COPY_BLOCK = 1024
# Execution buffer into which Helios writes the count of device-backed KV page ids.
KV_DEVICE_PAGES_BUFFER = "kv_device_pages"


@dataclass(frozen=True)
class HistoryStaging:
    """A declared staging range and the scalar that holds the device page count.

    ``first`` and ``pages`` give the staging page ids of every staged plane.
    ``device_pages`` is an int64 scalar that Helios fills after cache allocation;
    page ids at or above it are host-backed.
    """

    first: int
    pages: int
    device_pages: torch.Tensor


def staging_contract(staging: HistoryStaging, arenas: Iterable[Iterable[str]]) -> dict:
    """Return the cache contract's staging declaration.

    Each arena lists the names of planes that share one device buffer over the staging
    range; every plane of an arena has the same page size. The model's execution
    buffers must bind ``staging.device_pages`` as ``KV_DEVICE_PAGES_BUFFER``.
    """
    return dict(first_page=staging.first, pages=staging.pages,
                arenas=[dict(planes=list(planes)) for planes in arenas],
                device_pages_buffer=KV_DEVICE_PAGES_BUFFER)


def history_staging_range(*, maximum_pages: int, context_pages: int, units: Iterable[int],
                          granularity: int) -> tuple[int, int]:
    """Place one context of staging pages at or above ``maximum_pages``.

    Returns ``(first, pages)``. Both are multiples of the smallest page count at which
    every staged plane's byte offset is a multiple of the mapping ``granularity``, so
    Helios can map each arena's buffer at that range of every plane it names.
    """
    units = tuple(units)
    if not units or min(units) <= 0 or granularity <= 0 or maximum_pages <= 0 or context_pages <= 0:
        raise ValueError("history staging needs positive page units, granularity, and capacities")
    align = math.lcm(*(granularity // math.gcd(granularity, unit) for unit in units))
    return -(-maximum_pages // align) * align, -(-context_pages // align) * align


@triton.jit
def _plan_history_staging(PageTable, Requests, Lengths, Prefilling, Positions, DevicePages,
                          Staged, Sources, Count, table_stride, staged_stride,
                          ROWS: tl.constexpr, TOKENS: tl.constexpr, WIDTH: tl.constexpr,
                          PAGE_SIZE: tl.constexpr, FIRST: tl.constexpr, PAGES: tl.constexpr,
                          BLOCK_T: tl.constexpr, BLOCK_W: tl.constexpr, BY_REQUEST: tl.constexpr):
    """Assign staging pages, in row order, to the step's host-resident history pages.

    With ``BY_REQUEST``, a row takes part when it is prefilling and owns a token row of
    the step, and its used pages end at its sequence length; a decode row of a mixed step
    reads its few selected rows in place. Without it, the single row's used pages end
    after the step's last valid position. Each used page whose physical id is at or above
    the device page count receives the next staging slot while slots remain; the staged
    table maps it to ``FIRST + slot`` and keeps every other entry.
    """
    device_pages = tl.load(DevicePages)
    base = tl.zeros((), dtype=tl.int32)
    for row in range(ROWS):
        if BY_REQUEST:
            present = tl.zeros((), dtype=tl.int32)
            for start in range(0, TOKENS, BLOCK_T):
                tokens = start + tl.arange(0, BLOCK_T)
                owner = tl.load(Requests + tokens, mask=tokens < TOKENS, other=-1)
                present += tl.sum((owner == row).to(tl.int32), axis=0)
            length = tl.load(Lengths + row).to(tl.int64)
            prefilling = tl.load(Prefilling + row).to(tl.int1)
            used = tl.where(prefilling & (present > 0), (length + PAGE_SIZE - 1) // PAGE_SIZE, 0)
        else:
            last = tl.full((), -1, tl.int64)
            for start in range(0, TOKENS, BLOCK_T):
                tokens = start + tl.arange(0, BLOCK_T)
                positions = tl.load(Positions + tokens, mask=tokens < TOKENS, other=-1)
                last = tl.maximum(last, tl.max(positions, axis=0))
            used = (last + PAGE_SIZE) // PAGE_SIZE
        for start in range(0, WIDTH, BLOCK_W):
            columns = start + tl.arange(0, BLOCK_W)
            inside = columns < WIDTH
            page = tl.load(PageTable + row * table_stride + columns, mask=inside, other=0)
            host = inside & (columns < used) & (page.to(tl.int64) >= device_pages)
            wanted = host.to(tl.int32)
            slot = base + tl.cumsum(wanted, axis=0) - 1
            staged = host & (slot < PAGES)
            tl.store(Sources + slot, page, mask=staged)
            tl.store(Staged + row * staged_stride + columns, tl.where(staged, FIRST + slot, page),
                     mask=inside)
            base += tl.sum(wanted, axis=0)
    tl.store(Count, tl.minimum(base, PAGES))


@triton.jit
def _copy_staged_pages(Plane, Sources, Count,
                       FIRST: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    """Copy one planned host page of a plane into its staging page, as int32 words."""
    slot = tl.program_id(0)
    if slot < tl.load(Count):
        plane = Plane.to(tl.pointer_type(tl.int32), bitcast=True)
        source = tl.load(Sources + slot).to(tl.int64) * WORDS
        target = (FIRST + slot).to(tl.int64) * WORDS
        for start in range(0, WORDS, BLOCK):
            words = start + tl.arange(0, BLOCK)
            inside = words < WORDS
            tl.store(plane + target + words, tl.load(plane + source + words, mask=inside), mask=inside)


def _page_words(plane: torch.Tensor) -> int:
    """Return the int32 words in one page of a contiguous page-major plane."""
    if not plane.is_contiguous():
        raise ValueError("history staging requires contiguous page planes")
    page_bytes = plane[0].numel() * plane.element_size()
    if page_bytes % 4:
        raise ValueError("history staging requires page planes of whole int32 words")
    return page_bytes // 4


class PreparedHistoryStaging:
    """Captured plan and per-plane copies that stage a prefill step's host-resident pages.

    ``page_table`` holds one int32 page-table row per request slot, and ``planes`` are the
    layer's page-major KV planes that attention reads. Give either ``positions``, the
    step's int64 token positions with ``-1`` padding, for a step that carries one request,
    or ``requests``, ``lengths``, and ``prefilling``: each token row's int64 request slot
    (``-1`` when inactive), each slot's int32 sequence length after the step, and each
    slot's prefill flag. The staged table is a fixed-address buffer that attention binds
    in place of ``page_table``. Call after the layer's KV write and before its attention.
    A call may pass the step's metadata tensors and the layer's planes when the caller
    holds them at call time; they must keep the prepared shapes, dtypes, and page sizes.
    """

    def __init__(self, staging: HistoryStaging, page_table: torch.Tensor,
                 planes: tuple[torch.Tensor, ...], *, positions: torch.Tensor | None = None,
                 requests: torch.Tensor | None = None, lengths: torch.Tensor | None = None,
                 prefilling: torch.Tensor | None = None):
        if page_table.ndim != 2 or page_table.dtype != torch.int32 or page_table.stride(1) != 1:
            raise ValueError("history staging requires an int32 page table with contiguous rows")
        rows, width = page_table.shape
        by_request = requests is not None
        if by_request:
            if positions is not None or lengths is None or prefilling is None:
                raise ValueError("history staging takes either positions or requests, lengths, and prefill flags")
            if (requests.ndim != 1 or requests.dtype != torch.int64
                    or lengths.shape != (rows,) or lengths.dtype != torch.int32
                    or prefilling.shape != (rows,) or prefilling.dtype != torch.bool):
                raise ValueError("history staging requires int64 request rows, int32 lengths, and "
                                 "boolean prefill flags for every page-table row")
            tokens_source = requests
        else:
            if positions is None or lengths is not None or prefilling is not None:
                raise ValueError("history staging takes either positions or requests, lengths, and prefill flags")
            if rows != 1 or positions.ndim != 1 or positions.dtype != torch.int64:
                raise ValueError("position-driven history staging requires one page-table row and "
                                 "int64 token positions")
            tokens_source = positions
        if staging.device_pages.numel() != 1 or staging.device_pages.dtype != torch.int64:
            raise ValueError("history staging requires an int64 device-page scalar")
        if staging.first < 0 or staging.pages <= 0 or not planes:
            raise ValueError("history staging requires a nonempty staging range and planes")
        device = page_table.device
        self.staged = persistent_empty(tuple(page_table.shape), torch.int32, device)
        self.staged.copy_(page_table)
        self.sources = persistent_empty((staging.pages,), torch.int32, device)
        self.count = persistent_empty((1,), torch.int32, device)
        self.count.zero_()
        tokens = tokens_source.shape[0]
        self.plan_options = dict(
            ROWS=rows, TOKENS=tokens, WIDTH=width, PAGE_SIZE=planes[0].shape[1],
            FIRST=staging.first, PAGES=staging.pages,
            BLOCK_T=min(1024, triton.next_power_of_2(tokens)),
            BLOCK_W=min(1024, triton.next_power_of_2(width)), BY_REQUEST=by_request,
            num_warps=4, num_stages=1,
        )
        self.by_request, self.device_pages = by_request, staging.device_pages
        self.step = dict(page_table=page_table, positions=positions, requests=requests,
                         lengths=lengths, prefilling=prefilling)
        self.planes = tuple(planes)
        self.plan = prepare_triton(_plan_history_staging, self._plan_args(**self.step), (1, 1, 1),
                                   **self.plan_options)
        self.copies = []
        for plane in self.planes:
            words = _page_words(plane)
            options = dict(FIRST=staging.first, WORDS=words,
                           BLOCK=min(_COPY_BLOCK, triton.next_power_of_2(words)),
                           num_warps=4, num_stages=1)
            grid = (staging.pages, 1, 1)
            prepared = prepare_triton(_copy_staged_pages, (plane, self.sources, self.count), grid, **options)
            self.copies.append((prepared, plane.shape[1:], plane.dtype, grid, options))

    def _plan_args(self, *, page_table, positions, requests, lengths, prefilling):
        # Pointer arguments the selected mode never reads alias the page table.
        return (
            page_table,
            requests if self.by_request else page_table,
            lengths if self.by_request else page_table,
            prefilling if self.by_request else page_table,
            page_table if self.by_request else positions,
            self.device_pages, self.staged, self.sources, self.count,
            page_table.stride(0), self.staged.stride(0),
        )

    def __call__(self, *, planes: tuple[torch.Tensor, ...] | None = None, **step) -> torch.Tensor:
        """Stage this layer's host-resident pages; return the table attention reads."""
        if set(step) - set(self.step):
            raise TypeError(f"unknown history staging inputs: {sorted(set(step) - set(self.step))}")
        planes = self.planes if planes is None else tuple(planes)
        if len(planes) != len(self.copies):
            raise ValueError("history staging received a different number of planes")
        launch_triton(_plan_history_staging, self.plan.compiled, self._plan_args(**{**self.step, **step}),
                      (1, 1, 1), **self.plan_options)
        for plane, (prepared, shape, dtype, grid, options) in zip(planes, self.copies):
            if plane.shape[1:] != shape or plane.dtype != dtype:
                raise ValueError("history staging planes must keep the prepared page layout")
            launch_triton(_copy_staged_pages, prepared.compiled, (plane, self.sources, self.count),
                          grid, **options)
        return self.staged


__all__ = ["KV_DEVICE_PAGES_BUFFER", "HistoryStaging", "PreparedHistoryStaging", "history_staging_range",
           "staging_contract"]
