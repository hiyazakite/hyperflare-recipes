# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""History staging remaps exactly the used host-resident pages and copies their bytes."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                                reason="set FLARE_RUN_CUDA_TESTS=1 to run CUDA tests")

PAGE = 64
FIRST = 256
DEVICE_PAGES = 64


def _case(staging_pages: int, last_position: int):
    from hyperflare_recipes.components.staged_history import HistoryStaging, PreparedHistoryStaging

    torch.manual_seed(0)
    device = torch.device("cuda")
    width = 40
    total = FIRST + staging_pages
    # FP8 key/value planes and float32 scale planes, as Sparse MQA stores them.
    key = torch.randint(0, 255, (total, PAGE, 1, 256), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    value = torch.randint(0, 255, (total, PAGE, 1, 256), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    scales = torch.randn((total, PAGE, 1, 2), dtype=torch.float32, device=device)
    # Logical pages alternate between device ids (< 64) and host ids (64..255).
    table = torch.tensor([[(i * 7) % DEVICE_PAGES if i % 2 else DEVICE_PAGES + (i * 13) % 192
                           for i in range(width)]], dtype=torch.int32, device=device)
    tokens = 128
    positions = torch.full((tokens,), -1, dtype=torch.int64, device=device)
    positions[:100] = torch.arange(last_position - 99, last_position + 1, device=device)
    device_pages = torch.tensor([DEVICE_PAGES], dtype=torch.int64, device=device)
    staging = HistoryStaging(first=FIRST, pages=staging_pages, device_pages=device_pages)
    planes = (key, value, scales)
    before = tuple(plane.view(torch.uint8).clone() if plane.dtype != torch.float32 else plane.clone()
                   for plane in planes)
    prepared = PreparedHistoryStaging(staging, table, planes, positions=positions)
    staged = prepared().clone()
    torch.cuda.synchronize()
    return table, staged, planes, before, staging_pages


@pytest.mark.parametrize("staging_pages,expected_staged", [(32, None), (4, 4)])
def test_stages_used_host_pages_in_order_and_copies_their_bytes(staging_pages, expected_staged):
    last_position = 30 * PAGE + 5  # 31 used logical pages
    table, staged, planes, before, capacity = _case(staging_pages, last_position)
    used = last_position // PAGE + 1
    host = [column for column in range(used) if int(table[0, column]) >= DEVICE_PAGES]
    count = min(len(host), capacity)
    if expected_staged is not None:
        assert count == expected_staged
    for slot, column in enumerate(host[:count]):
        assert int(staged[0, column]) == FIRST + slot
        source, target = int(table[0, column]), FIRST + slot
        for plane, original in zip(planes, before):
            raw = plane.view(torch.uint8) if plane.dtype != torch.float32 else plane
            assert torch.equal(raw[target], original[source])
    staged_columns = set(host[:count])
    for column in range(table.shape[1]):
        if column not in staged_columns:
            assert int(staged[0, column]) == int(table[0, column])
    # Nothing outside the claimed staging pages changes.
    for plane, original in zip(planes, before):
        raw = plane.view(torch.uint8) if plane.dtype != torch.float32 else plane
        assert torch.equal(raw[:FIRST], original[:FIRST])
        assert torch.equal(raw[FIRST + count:], original[FIRST + count:])


def test_device_resident_history_stages_nothing():
    from hyperflare_recipes.components.staged_history import HistoryStaging, PreparedHistoryStaging

    device = torch.device("cuda")
    key = torch.zeros((FIRST + 8, PAGE, 1, 256), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    table = torch.arange(10, dtype=torch.int32, device=device).view(1, 10) + DEVICE_PAGES
    positions = torch.arange(640, dtype=torch.int64, device=device)
    # Preparation fills the device-page scalar past every page id, so nothing is staged.
    staging = HistoryStaging(first=FIRST, pages=8,
                             device_pages=torch.tensor([1 << 62], dtype=torch.int64, device=device))
    prepared = PreparedHistoryStaging(staging, table, (key,), positions=positions)
    assert torch.equal(prepared(), table)
    assert int(prepared.count) == 0


@pytest.mark.parametrize("staging_pages", [64, 12])
def test_request_rows_stage_prefilling_rows_in_order(staging_pages):
    """Only prefilling rows that own step tokens stage pages, in row order, up to capacity."""
    from hyperflare_recipes.components.staged_history import HistoryStaging, PreparedHistoryStaging

    torch.manual_seed(1)
    device = torch.device("cuda")
    rows, width = 4, 24
    total = FIRST + staging_pages
    key = torch.randint(0, 255, (total, PAGE, 2, 256), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    value = torch.randint(0, 255, (total, PAGE, 2, 256), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    table = torch.tensor([[DEVICE_PAGES + (row * 31 + i * 5) % 192 if (row + i) % 3 else (row + i) % DEVICE_PAGES
                           for i in range(width)] for row in range(rows)], dtype=torch.int32, device=device)
    # Row 0 prefills with step tokens, row 1 decodes, row 2 prefills without step tokens,
    # and row 3 prefills with step tokens; inactive token rows carry request -1.
    requests = torch.tensor([0] * 600 + [1] * 2 + [3] * 400 + [-1] * 22, dtype=torch.int64, device=device)
    lengths = torch.tensor([10 * PAGE + 3, 20 * PAGE, 15 * PAGE, 7 * PAGE], dtype=torch.int32, device=device)
    prefilling = torch.tensor([True, False, True, True], device=device)
    staging = HistoryStaging(first=FIRST, pages=staging_pages,
                             device_pages=torch.tensor([DEVICE_PAGES], dtype=torch.int64, device=device))
    before = (key.view(torch.uint8).clone(), value.view(torch.uint8).clone())
    prepared = PreparedHistoryStaging(staging, torch.full_like(table, -1), (key, value),
                                      requests=requests, lengths=lengths, prefilling=prefilling)
    # The step's metadata and planes arrive at call time, as a rebound layer passes them.
    staged = prepared(page_table=table, planes=(key, value), requests=requests, lengths=lengths,
                      prefilling=prefilling).clone()
    torch.cuda.synchronize()
    expected = []
    for row, pages in ((0, 11), (3, 7)):
        expected += [(row, column) for column in range(pages) if int(table[row, column]) >= DEVICE_PAGES]
    count = min(len(expected), staging_pages)
    assert int(prepared.count) == count
    claimed = {}
    for slot, (row, column) in enumerate(expected[:count]):
        assert int(staged[row, column]) == FIRST + slot
        claimed[(row, column)] = slot
        source = int(table[row, column])
        assert torch.equal(key.view(torch.uint8)[FIRST + slot], before[0][source])
        assert torch.equal(value.view(torch.uint8)[FIRST + slot], before[1][source])
    for row in range(rows):
        for column in range(width):
            if (row, column) not in claimed:
                assert int(staged[row, column]) == int(table[row, column])
    for plane, original in zip((key, value), before):
        assert torch.equal(plane.view(torch.uint8)[:FIRST], original[:FIRST])
        assert torch.equal(plane.view(torch.uint8)[FIRST + count:], original[FIRST + count:])
