# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and bypass checks for host-only PreparedSelectedRowStaging."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="set FLARE_RUN_CUDA_TESTS=1 to run CUDA tests",
)

PAGE = 64
K_SEL = 2051


def _make_planes(total_pages: int, device: torch.device, seed: int = 0):
    gen = torch.Generator(device=device).manual_seed(seed)
    k = torch.randn((total_pages, PAGE, 2, 256), dtype=torch.bfloat16, device=device, generator=gen).to(
        torch.float8_e4m3fn
    )
    v = torch.randn((total_pages, PAGE, 2, 256), dtype=torch.bfloat16, device=device, generator=gen).to(
        torch.float8_e4m3fn
    )
    return k, v


def test_host_only_gather_and_remapping_parity():
    from hyperflare_recipes.components.selected_row_staging import PreparedSelectedRowStaging
    from hyperflare_recipes.components.staged_history import HistoryStaging

    device = torch.device("cuda")
    batch, width, table_width = 4, 6, 320
    pages_per_req = (width * K_SEL + 63) // 64  # 193
    dev_pages = 256
    first_staging = 512
    total_pages = first_staging + batch * pages_per_req
    tokens = batch * width
    k, v = _make_planes(total_pages, device, seed=1)
    before_k, before_v = k.view(torch.uint8).clone(), v.view(torch.uint8).clone()

    bt = torch.full((batch, table_width), -1, dtype=torch.int32, device=device)
    # Req 0: device-only (bypass).
    # Req 1: mixed dev+host (long context).
    # Req 2: short context with host pages (now stages host pages < min_qpos >> 6!).
    # Req 3: host-only (long context, > 193 host pages -> exercises M = staging_pages_per_req).
    bt[0] = torch.arange(table_width, dtype=torch.int32, device=device) % dev_pages
    bt[1] = (torch.arange(table_width, dtype=torch.int32, device=device) * 3) % first_staging
    bt[2] = dev_pages + (torch.arange(table_width, dtype=torch.int32, device=device) % (first_staging - dev_pages))
    bt[3] = dev_pages + (torch.arange(table_width, dtype=torch.int32, device=device) % (first_staging - dev_pages))

    sel = torch.full((tokens, K_SEL), -1, dtype=torch.int32, device=device)
    qpos = torch.full((tokens,), -1, dtype=torch.int64, device=device)
    qsl = torch.arange(batch + 1, dtype=torch.int32, device=device) * width
    torch.manual_seed(7)
    for r in range(batch):
        base_pos = 1000 if r == 2 else 18000
        qpos[r * width : (r + 1) * width] = torch.arange(base_pos, base_pos + width, device=device)
        shared = torch.randint(0, base_pos, (K_SEL,), dtype=torch.int32, device=device)
        for j in range(width):
            row = shared.clone()
            row[:100] = torch.randint(0, base_pos, (100,), dtype=torch.int32, device=device)
            sel[r * width + j] = row
    # Inject a future (invalid causal) position into req 1 -> must become -1.
    sel[width + 0, 0] = 20000
    # Inject a boundary-page host row (page_col == min_qpos >> 6) into req 2 -> must stay unchanged!
    boundary_lp = (1000 // PAGE) * PAGE
    sel[2 * width + 1, 0] = boundary_lp
    sel[2 * width + 2, 0] = boundary_lp + 1
    assert boundary_lp + 1 <= 1002

    staging = HistoryStaging(
        first=first_staging,
        pages=batch * pages_per_req,
        device_pages=torch.tensor([dev_pages], dtype=torch.int64, device=device),
    )
    prepared = PreparedSelectedRowStaging(
        staging, batch=batch, table_width=table_width, tokens=tokens, k_sel=K_SEL,
        staging_pages_per_req=pages_per_req, device=device,
    )
    staged_bt, staged_sel = prepared(k, v, bt, sel, qpos, qsl)
    torch.cuda.synchronize()

    # Req 0 (VRAM-only) takes fast bypass.
    assert int(prepared.req_uses_staging[0]) == 0
    assert int(prepared.req_counts[0]) == 0
    used_cols_0 = (int(qpos[width - 1]) // PAGE) + 1
    assert torch.equal(staged_bt[0, :used_cols_0], bt[0, :used_cols_0])
    assert torch.equal(staged_sel[:width], sel[:width])

    # Reqs 1, 2, 3 stage ONLY unique host rows strictly below min_qpos's page boundary.
    for r in (1, 2, 3):
        min_qp = int(qpos[r * width : (r + 1) * width].min())
        safe_lim = min_qp // PAGE
        expected_host = set()
        for j in range(width):
            qr = r * width + j
            qp = int(qpos[qr])
            for lp in sel[qr].tolist():
                if 0 <= lp <= qp:
                    pc = lp // PAGE
                    if pc < safe_lim and int(bt[r, pc]) >= dev_pages:
                        expected_host.add(lp)
        assert int(prepared.req_uses_staging[r]) == (1 if expected_host else 0)
        assert int(prepared.req_counts[r]) == len(expected_host)

        for j in range(width):
            qr = r * width + j
            qp = int(qpos[qr])
            orig_row = sel[qr].tolist()
            stg_row = staged_sel[qr].tolist()
            for lp, sp in zip(orig_row, stg_row, strict=True):
                if lp < 0 or lp > qp:
                    assert sp == -1
                else:
                    pc = lp // PAGE
                    orig_phys = int(bt[r, pc])
                    if orig_phys < dev_pages or pc >= safe_lim:
                        # VRAM and boundary-page rows must stay unchanged and in-place!
                        assert sp == lp
                        assert int(staged_bt[r, sp // PAGE]) == orig_phys
                    else:
                        assert 0 <= sp < min_qp
                        stg_phys = int(staged_bt[r, sp // PAGE])
                        assert first_staging + r * pages_per_req <= stg_phys < first_staging + (r + 1) * pages_per_req
                        assert torch.equal(k.view(torch.uint8)[stg_phys, sp % PAGE], before_k[orig_phys, lp % PAGE])
                        assert torch.equal(v.view(torch.uint8)[stg_phys, sp % PAGE], before_v[orig_phys, lp % PAGE])


def test_bypass_preserves_all_used_columns_past_staging_pages():
    from hyperflare_recipes.components.selected_row_staging import PreparedSelectedRowStaging
    from hyperflare_recipes.components.staged_history import HistoryStaging

    device = torch.device("cuda")
    batch, width, table_width = 1, 1, 512
    pages_per_req = (width * K_SEL + 63) // 64  # 33 < 512
    dev_pages = 64
    first_staging = 128
    k, v = _make_planes(first_staging + pages_per_req, device)
    staging = HistoryStaging(
        first=first_staging,
        pages=pages_per_req,
        device_pages=torch.tensor([dev_pages], dtype=torch.int64, device=device),
    )
    prepared = PreparedSelectedRowStaging(
        staging, batch=batch, table_width=table_width, tokens=1, k_sel=K_SEL,
        staging_pages_per_req=pages_per_req, device=device,
    )
    bt1 = torch.arange(table_width, dtype=torch.int32, device=device).view(1, table_width) % dev_pages
    bt2 = (bt1 + 17) % dev_pages
    sel = torch.zeros((1, K_SEL), dtype=torch.int32, device=device)
    qpos = torch.tensor([16000], dtype=torch.int64, device=device)
    used_cols = (16000 // PAGE) + 1
    qsl = torch.tensor([0, 1], dtype=torch.int32, device=device)

    out1, _ = prepared(k, v, bt1, sel, qpos, qsl)
    assert torch.equal(out1[0, :used_cols], bt1[0, :used_cols])
    out2, _ = prepared(k, v, bt2, sel, qpos, qsl)
    assert torch.equal(out2[0, :used_cols], bt2[0, :used_cols])


def test_overflow_width_bypasses_cleanly():
    from hyperflare_recipes.components.selected_row_staging import PreparedSelectedRowStaging
    from hyperflare_recipes.components.staged_history import HistoryStaging

    device = torch.device("cuda")
    batch, table_width, tokens = 1, 320, 4
    pages_per_req = 33  # 2,112 slots < 4 * 2051
    dev_pages = 64
    first_staging = 256
    k, v = _make_planes(first_staging + pages_per_req, device)
    staging = HistoryStaging(
        first=first_staging,
        pages=pages_per_req,
        device_pages=torch.tensor([dev_pages], dtype=torch.int64, device=device),
    )
    prepared = PreparedSelectedRowStaging(
        staging, batch=batch, table_width=table_width, tokens=tokens, k_sel=K_SEL,
        staging_pages_per_req=pages_per_req, device=device,
    )
    bt = (dev_pages + torch.arange(table_width, dtype=torch.int32, device=device) % 128).view(1, table_width)
    sel = torch.arange(K_SEL, dtype=torch.int32, device=device).unsqueeze(0).expand(tokens, K_SEL).contiguous()
    qpos = torch.full((tokens,), 20000, dtype=torch.int64, device=device)
    used_cols = (20000 // PAGE) + 1
    qsl = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    staged_bt, staged_sel = prepared(k, v, bt, sel, qpos, qsl)
    torch.cuda.synchronize()
    assert int(prepared.req_uses_staging[0]) == 0
    assert int(prepared.req_counts[0]) == 0
    assert torch.equal(staged_bt[0, :used_cols], bt[0, :used_cols])
    assert torch.equal(staged_sel, sel)


def test_boundary_page_and_attention_bit_exact_parity():
    """Verify b12x SelectedPositionPagedForwardKernel output is bit-exact with host-only staging."""
    from flashinfer.experimental.b12x.attention.paged._selected_forward import (
        launch_selected_paged_gqa_direct,
    )
    from hyperflare_recipes.components.selected_row_staging import PreparedSelectedRowStaging
    from hyperflare_recipes.components.staged_history import HistoryStaging

    device = torch.device("cuda")
    batch, width, table_width = 2, 4, 400
    pages_per_req = (width * K_SEL + 63) // 64
    dev_pages = 128
    first_staging = 512
    tokens = batch * width
    k, v = _make_planes(first_staging + batch * pages_per_req, device, seed=11)
    k_ref, v_ref = k.clone(), v.clone()
    bt = torch.arange(batch * table_width, dtype=torch.int32, device=device).view(batch, table_width) % first_staging

    q = torch.randn((tokens, 16, 256), dtype=torch.bfloat16, device=device)
    req_ids = torch.arange(batch, device=device).repeat_interleave(width).to(torch.int64)
    qpos = torch.tensor(
        [1000, 1001, 1002, 1003, 18000, 18001, 18002, 18003], dtype=torch.int64, device=device
    )
    qsl = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
    torch.manual_seed(99)
    sel = torch.full((tokens, K_SEL), -1, dtype=torch.int32, device=device)
    for r in range(batch):
        base = int(qpos[r * width])
        for j in range(width):
            sel[r * width + j] = torch.randint(0, base + j + 1, (K_SEL,), dtype=torch.int32, device=device)
    # Force boundary-page hits on both requests (including host pages).
    sel[0, 0] = (1000 // PAGE) * PAGE
    sel[4, 0] = (18000 // PAGE) * PAGE

    k_scale = torch.ones((1,), dtype=torch.float32, device=device)
    v_scale = torch.ones((1,), dtype=torch.float32, device=device)
    out_ref = torch.empty_like(q)
    launch_selected_paged_gqa_direct(
        query=q, key_cache=k_ref, value_cache=v_ref, k_descale=k_scale, v_descale=v_scale,
        block_table=bt, request_ids=req_ids, selected_positions=sel, query_positions=qpos,
        output=out_ref, output_lse=None, softmax_scale=256 ** -0.5, kv_warps=4,
        selected_forward_fp8=False,
    )

    staging = HistoryStaging(
        first=first_staging,
        pages=batch * pages_per_req,
        device_pages=torch.tensor([dev_pages], dtype=torch.int64, device=device),
    )
    prepared = PreparedSelectedRowStaging(
        staging, batch=batch, table_width=table_width, tokens=tokens, k_sel=K_SEL,
        staging_pages_per_req=pages_per_req, device=device,
    )
    staged_bt, staged_sel = prepared(k, v, bt, sel, qpos, qsl)
    out_stg = torch.empty_like(q)
    launch_selected_paged_gqa_direct(
        query=q, key_cache=k, value_cache=v, k_descale=k_scale, v_descale=v_scale,
        block_table=staged_bt, request_ids=req_ids, selected_positions=staged_sel, query_positions=qpos,
        output=out_stg, output_lse=None, softmax_scale=256 ** -0.5, kv_warps=4,
        selected_forward_fp8=False,
    )
    torch.cuda.synchronize()
    max_diff = (out_ref.float() - out_stg.float()).abs().max().item()
    assert max_diff == 0.0, f"expected bit-exact parity, got max_diff={max_diff}"


def _make_mqa_block128_planes(total_pages: int, device: torch.device, seed: int = 0):
    gen = torch.Generator(device=device).manual_seed(seed)
    k = torch.randn((total_pages, PAGE, 1, 256), dtype=torch.bfloat16, device=device, generator=gen).to(
        torch.float8_e4m3fn
    )
    v = torch.randn((total_pages, PAGE, 1, 256), dtype=torch.bfloat16, device=device, generator=gen).to(
        torch.float8_e4m3fn
    )
    ks = torch.rand((total_pages, PAGE, 1, 2), dtype=torch.float32, device=device, generator=gen) * 0.5 + 0.5
    vs = torch.rand((total_pages, PAGE, 1, 2), dtype=torch.float32, device=device, generator=gen) * 0.5 + 0.5
    return k, v, ks, vs


def test_mqa_block128_host_only_parity():
    """Verify FP8 block-128 MQA staging with non-contiguous request_ids and inactive rows."""
    from flashinfer.experimental.b12x.attention.paged._selected_forward import (
        launch_selected_paged_gqa_direct,
    )
    from hyperflare_recipes.components.selected_row_staging import PreparedMQASelectedRowStaging
    from hyperflare_recipes.components.staged_history import HistoryStaging

    device = torch.device("cuda")
    batch, width, k_sel, table_width = 4, 6, 2048, 400
    pages_per_req = min(192, (width * k_sel + 63) // 64)  # 192
    dev_pages = 128
    first_staging = 512
    tokens = batch * width
    k, v, ks, vs = _make_mqa_block128_planes(first_staging + batch * pages_per_req, device, seed=21)
    k_ref, v_ref, ks_ref, vs_ref = k.clone(), v.clone(), ks.clone(), vs.clone()

    bt = torch.full((batch, table_width), -1, dtype=torch.int32, device=device)
    bt[0] = torch.arange(table_width, dtype=torch.int32, device=device) % dev_pages  # VRAM-only bypass
    bt[1] = (torch.arange(table_width, dtype=torch.int32, device=device) * 3) % first_staging  # mixed
    bt[2] = dev_pages + (torch.arange(table_width, dtype=torch.int32, device=device) % (first_staging - dev_pages))
    bt[3] = torch.arange(table_width, dtype=torch.int32, device=device) % dev_pages  # inactive

    # Interleave request_ids non-contiguously and include -1 inactive rows.
    req_ids = torch.tensor(
        [1, 0, -1, 2, 1, 0, 2, 1, -1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, -1, -1, -1, -1],
        dtype=torch.int32,
        device=device,
    )
    qpos = torch.full((tokens,), -1, dtype=torch.int64, device=device)
    sel = torch.full((tokens, k_sel), -1, dtype=torch.int32, device=device)
    torch.manual_seed(123)
    per_req_pos = {0: 16000, 1: 18000, 2: 1200}  # req 2 is short context with host pages
    for qr in range(tokens):
        r = int(req_ids[qr])
        if r >= 0:
            p = per_req_pos[r]
            per_req_pos[r] += 1
            qpos[qr] = p
            sel[qr] = torch.randint(0, p + 1, (k_sel,), dtype=torch.int32, device=device)
    # Force a boundary-page hit on req 2 and a future position on req 1.
    req2_rows = (req_ids == 2).nonzero().flatten()
    sel[int(req2_rows[0]), 0] = (1200 // PAGE) * PAGE
    req1_rows = (req_ids == 1).nonzero().flatten()
    sel[int(req1_rows[0]), 0] = 25000

    # Replace -1 request_ids with 0 and qpos=-1 for the direct kernel reference (inactive rows masked).
    safe_req_ids = req_ids.clamp_min(0)
    q = torch.randn((tokens, 16, 256), dtype=torch.bfloat16, device=device)
    out_ref = torch.zeros_like(q)
    launch_selected_paged_gqa_direct(
        query=q, key_cache=k_ref, value_cache=v_ref, k_descale=None, v_descale=None,
        key_scales=ks_ref, value_scales=vs_ref,
        block_table=bt, request_ids=safe_req_ids, selected_positions=sel, query_positions=qpos,
        output=out_ref, output_lse=None, softmax_scale=256 ** -0.5, kv_warps=4,
        selected_forward_fp8=False,
    )

    staging = HistoryStaging(
        first=first_staging,
        pages=batch * pages_per_req,
        device_pages=torch.tensor([dev_pages], dtype=torch.int64, device=device),
    )
    prepared = PreparedMQASelectedRowStaging(
        staging, batch=batch, table_width=table_width, tokens=tokens, k_sel=k_sel,
        staging_pages_per_req=pages_per_req, device=device,
    )
    staged_bt, staged_sel = prepared(k, v, ks, vs, bt, sel, req_ids, qpos)
    torch.cuda.synchronize()

    # Req 0 (VRAM-only) and Req 3 (inactive) must bypass.
    assert int(prepared.req_uses_staging[0]) == 0
    assert int(prepared.req_counts[0]) == 0
    assert int(prepared.req_uses_staging[3]) == 0
    assert int(prepared.req_counts[3]) == 0

    # Check exact unique host counts for Req 1 and Req 2.
    for r in (1, 2):
        rows_r = (req_ids == r).nonzero().flatten().tolist()
        min_qp = min(int(qpos[qr]) for qr in rows_r)
        safe_lim = min_qp // PAGE
        exp_host = set()
        for qr in rows_r:
            qp = int(qpos[qr])
            for lp in sel[qr].tolist():
                if 0 <= lp <= qp and (lp // PAGE) < safe_lim and int(bt[r, lp // PAGE]) >= dev_pages:
                    exp_host.add(lp)
        assert int(prepared.req_counts[r]) == len(exp_host)
        assert int(prepared.req_uses_staging[r]) == (1 if exp_host else 0)

    out_stg = torch.zeros_like(q)
    launch_selected_paged_gqa_direct(
        query=q, key_cache=k, value_cache=v, k_descale=None, v_descale=None,
        key_scales=ks, value_scales=vs,
        block_table=staged_bt, request_ids=safe_req_ids, selected_positions=staged_sel,
        query_positions=qpos, output=out_stg, output_lse=None, softmax_scale=256 ** -0.5, kv_warps=4,
        selected_forward_fp8=False,
    )
    torch.cuda.synchronize()
    active_mask = req_ids >= 0
    max_diff = (out_ref[active_mask].float() - out_stg[active_mask].float()).abs().max().item()
    assert max_diff == 0.0, f"expected bit-exact MQA parity, got max_diff={max_diff}"


def test_mqa_width8_overflow_fallback_bit_exact():
    """Verify 8 * 2048 = 16,384 completely disjoint host rows cleanly fall back with exact parity."""
    from flashinfer.experimental.b12x.attention.paged._selected_forward import (
        launch_selected_paged_gqa_direct,
    )
    from hyperflare_recipes.components.selected_row_staging import PreparedMQASelectedRowStaging
    from hyperflare_recipes.components.staged_history import HistoryStaging

    device = torch.device("cuda")
    batch, width, k_sel, table_width = 1, 8, 2048, 300
    pages_per_req = 192  # 12,288 slots < 16,384 disjoint host rows
    dev_pages = 32
    first_staging = 384
    tokens = width
    k, v, ks, vs = _make_mqa_block128_planes(first_staging + pages_per_req, device, seed=31)
    k_ref, v_ref, ks_ref, vs_ref = k.clone(), v.clone(), ks.clone(), vs.clone()

    bt = (dev_pages + (torch.arange(table_width, dtype=torch.int32, device=device) % (first_staging - dev_pages))).view(
        1, table_width
    )
    req_ids = torch.zeros((tokens,), dtype=torch.int32, device=device)
    qpos = torch.arange(18000, 18000 + tokens, dtype=torch.int64, device=device)
    # 16,384 strictly unique host positions (0% overlap!).
    sel = torch.arange(tokens * k_sel, dtype=torch.int32, device=device).view(tokens, k_sel)

    q = torch.randn((tokens, 16, 256), dtype=torch.bfloat16, device=device)
    out_ref = torch.zeros_like(q)
    launch_selected_paged_gqa_direct(
        query=q, key_cache=k_ref, value_cache=v_ref, k_descale=None, v_descale=None,
        key_scales=ks_ref, value_scales=vs_ref,
        block_table=bt, request_ids=req_ids, selected_positions=sel, query_positions=qpos,
        output=out_ref, output_lse=None, softmax_scale=256 ** -0.5, kv_warps=4,
        selected_forward_fp8=False,
    )

    staging = HistoryStaging(
        first=first_staging,
        pages=pages_per_req,
        device_pages=torch.tensor([dev_pages], dtype=torch.int64, device=device),
    )
    prepared = PreparedMQASelectedRowStaging(
        staging, batch=batch, table_width=table_width, tokens=tokens, k_sel=k_sel,
        staging_pages_per_req=pages_per_req, device=device,
    )
    staged_bt, staged_sel = prepared(k, v, ks, vs, bt, sel, req_ids, qpos)
    torch.cuda.synchronize()
    assert int(prepared.req_uses_staging[0]) == 0
    assert int(prepared.req_counts[0]) == 0
    used_cols = (int(qpos[-1]) // PAGE) + 1
    assert torch.equal(staged_bt[0, :used_cols], bt[0, :used_cols])
    assert torch.equal(staged_sel, sel)

    out_stg = torch.zeros_like(q)
    launch_selected_paged_gqa_direct(
        query=q, key_cache=k, value_cache=v, k_descale=None, v_descale=None,
        key_scales=ks, value_scales=vs,
        block_table=staged_bt, request_ids=req_ids, selected_positions=staged_sel,
        query_positions=qpos, output=out_stg, output_lse=None, softmax_scale=256 ** -0.5, kv_warps=4,
        selected_forward_fp8=False,
    )
    torch.cuda.synchronize()
    max_diff = (out_ref.float() - out_stg.float()).abs().max().item()
    assert max_diff == 0.0, f"expected bit-exact overflow fallback, got max_diff={max_diff}"


def test_mqa_zero_spill_fast_bypass():
    from hyperflare_recipes.components.selected_row_staging import PreparedMQASelectedRowStaging
    from hyperflare_recipes.components.staged_history import HistoryStaging

    device = torch.device("cuda")
    batch, width, k_sel, table_width = 2, 4, 2048, 512
    pages_per_req = 128
    dev_pages = 256
    first_staging = 512
    tokens = batch * width
    k, v, ks, vs = _make_mqa_block128_planes(first_staging + batch * pages_per_req, device, seed=41)
    bt = (torch.arange(batch * table_width, dtype=torch.int32, device=device).view(batch, table_width)) % dev_pages
    req_ids = torch.arange(batch, dtype=torch.int32, device=device).repeat_interleave(width)
    qpos = torch.full((tokens,), 20000, dtype=torch.int64, device=device)
    sel = torch.arange(k_sel, dtype=torch.int32, device=device).unsqueeze(0).expand(tokens, k_sel).contiguous()

    staging = HistoryStaging(
        first=first_staging,
        pages=batch * pages_per_req,
        device_pages=torch.tensor([dev_pages], dtype=torch.int64, device=device),
    )
    prepared = PreparedMQASelectedRowStaging(
        staging, batch=batch, table_width=table_width, tokens=tokens, k_sel=k_sel,
        staging_pages_per_req=pages_per_req, device=device,
    )
    staged_bt, staged_sel = prepared(k, v, ks, vs, bt, sel, req_ids, qpos)
    torch.cuda.synchronize()
    used_cols = (20000 // PAGE) + 1
    assert int(prepared.req_uses_staging[0]) == 0 and int(prepared.req_uses_staging[1]) == 0
    assert int(prepared.req_counts[0]) == 0 and int(prepared.req_counts[1]) == 0
    assert torch.equal(staged_bt[:, :used_cols], bt[:, :used_cols])
    assert torch.equal(staged_sel, sel)
