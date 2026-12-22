# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-request unique-token (selected-row) host KV staging for sparse decode attention.

With a two-tier KV cache, sparse decode attention (for example Qwen3.8 QSA MTP
verification) selects ~2,048 positions per query row, often hitting only a few
tokens inside each 64-token page. Whole-page staging would amplify PCIe traffic
by copying unused bytes in those pages; instead, this component deduplicates the
valid selected logical positions across each request's query rows into dense
slots inside the declared ``HistoryStaging`` VRAM range, gathers only those
unique 512-byte K and V rows via warp-vectorized ``uint4`` loads/stores, and
returns a staged block table and remapped ``selected_positions`` tensor.

Requests with zero host-resident selected positions, contexts shorter than the
per-request staging window, or steps where ``num_q * k_sel`` exceeds the
per-request staging slot budget take a zero-copy fast bypass that copies the
request's full block-table row and selected positions through unchanged.
"""

from __future__ import annotations

import itertools
import os
import weakref
from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline

from hyperflare_recipes.components.staged_history import HistoryStaging
from ignition.preparation.persistent import persistent_empty

_HASH_SIZE = 16384  # power of 2; 64 KiB int32 keys + 32 KiB int16 slots = 96 KiB (fits SM120 ~100 KiB limit).
_MAX_STAGING_SLOTS_PER_REQ = 12352  # 193 * 64; covers width=6 * 2051 = 12,306 with zero overflow.
_DEFAULT_CTAS_PER_REQ = 16
_SHARED_WORKSPACE_MAX_BATCH = 8
_SHARED_WORKSPACE_MIN_TABLE_WIDTH = 8192
_SHARED_WORKSPACE_MAX_TOKENS = 48
_SHARED_WORKSPACE_MIN_K_SEL = 2051
_SHARED_WORKSPACES: weakref.WeakKeyDictionary[torch.Tensor, tuple[torch.Tensor, ...]] = weakref.WeakKeyDictionary()
_MQA_MAX_STAGING_PAGES_PER_REQ = 192  # 192 * 64 = 12,288 slots (75% max load in kHashSize=16384).
_MQA_SHARED_MAX_BATCH = 8
_MQA_SHARED_MIN_TABLE_WIDTH = 16384
_MQA_SHARED_MAX_TOKENS = 64
_MQA_SHARED_MIN_K_SEL = 2048
_MQA_SHARED_WORKSPACES: weakref.WeakKeyDictionary[torch.Tensor, tuple[torch.Tensor, ...]] = weakref.WeakKeyDictionary()
_MQA_CONTEXTS: weakref.WeakValueDictionary[int, object] = weakref.WeakValueDictionary()
_MQA_HANDLES = itertools.count()

_CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

static constexpr int kHashSize = 16384;
static constexpr uint32_t kHashMask = kHashSize - 1;
static constexpr int32_t kEmptyKey = -1;

__device__ __forceinline__ uint32_t hash_pos(int32_t k) {
    uint32_t x = static_cast<uint32_t>(k);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static constexpr int kMaxStagingPagesPerReq = 193;

__global__ void plan_selected_rows_kernel(
    const int32_t* __restrict__ selected_positions,   // [rows, k_sel]
    const int64_t* __restrict__ query_positions,      // [rows]
    const int32_t* __restrict__ query_start_loc,      // [max_batch + 1]
    const int32_t* __restrict__ main_block_table,     // [max_batch, table_width]
    int32_t* __restrict__ staged_selected_positions,  // [rows, k_sel]
    int32_t* __restrict__ staged_block_table,         // [max_batch, table_width]
    int32_t* __restrict__ src_phys_rows,              // [max_batch, staging_slots_per_req]
    int32_t* __restrict__ req_counts,                 // [max_batch]
    int32_t* __restrict__ req_uses_staging,           // [max_batch]
    const int64_t* __restrict__ device_pages_ptr,     // [1]
    int table_width,
    int k_sel,
    int first_page,
    int staging_pages_per_req,
    int staging_slots_per_req
) {
    extern __shared__ uint8_t smem_raw[];
    int32_t* h_keys = reinterpret_cast<int32_t*>(smem_raw);                    // 64 KiB
    int16_t* h_slots = reinterpret_cast<int16_t*>(smem_raw + kHashSize * 4);   // 32 KiB
    __shared__ int32_t s_host_cols[kMaxStagingPagesPerReq];
    __shared__ int32_t s_num_host_cols;
    __shared__ int32_t s_count;
    __shared__ int32_t s_used_cols;
    __shared__ int32_t s_safe_host_col_limit;
    __shared__ int32_t s_width_ok;

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int q_start = query_start_loc[r];
    const int q_end = query_start_loc[r + 1];
    const int num_q = q_end - q_start;
    const int64_t device_pages = *device_pages_ptr;

    if (tid == 0) {
        s_count = 0;
        s_num_host_cols = 0;
        s_width_ok = (num_q > 0 && static_cast<int64_t>(num_q) * k_sel <= staging_slots_per_req) ? 1 : 0;
        int64_t min_qpos = INT64_MAX;
        int64_t max_qpos = -1;
        for (int qr = q_start; qr < q_end; ++qr) {
            const int64_t qp = query_positions[qr];
            if (qp >= 0) {
                if (qp < min_qpos) min_qpos = qp;
                if (qp > max_qpos) max_qpos = qp;
            }
        }
        if (max_qpos >= 0) {
            int32_t used = static_cast<int32_t>((max_qpos >> 6) + 1);
            s_used_cols = (used < table_width) ? used : table_width;
            int32_t safe_lim = static_cast<int32_t>(min_qpos >> 6);
            if (safe_lim < 0) safe_lim = 0;
            s_safe_host_col_limit = (safe_lim < table_width) ? safe_lim : table_width;
        } else {
            s_used_cols = 0;
            s_safe_host_col_limit = 0;
        }
    }
    __syncthreads();

    if (num_q <= 0) {
        if (tid == 0) {
            req_counts[r] = 0;
            req_uses_staging[r] = 0;
        }
        return;
    }

    const int32_t* bt_row = main_block_table + static_cast<int64_t>(r) * table_width;
    int32_t* sbt_row = staged_block_table + static_cast<int64_t>(r) * table_width;
    const int used_cols = s_used_cols;
    const int safe_host_col_limit = s_safe_host_col_limit;

    // Single pass over active block-table columns: mirror to staged table and collect
    // host-resident columns strictly below min_qpos's page boundary.
    for (int p = tid; p < used_cols; p += blockDim.x) {
        const int32_t pp = bt_row[p];
        sbt_row[p] = pp;
        if (s_width_ok && p < safe_host_col_limit && pp >= device_pages) {
            const int32_t slot = atomicAdd(&s_num_host_cols, 1);
            if (slot < staging_pages_per_req) {
                s_host_cols[slot] = p;
            }
        }
    }
    __syncthreads();

    const int num_host_cols = s_num_host_cols;
    // Fast 0%-spill / empty / overflow bypass: no k_sel scan, no 8192-wide copy.
    if (!s_width_ok || num_host_cols == 0) {
        const int total_sel = num_q * k_sel;
        const int32_t* src_s = selected_positions + static_cast<int64_t>(q_start) * k_sel;
        int32_t* dst_s = staged_selected_positions + static_cast<int64_t>(q_start) * k_sel;
        for (int i = tid; i < total_sel; i += blockDim.x) {
            dst_s[i] = src_s[i];
        }
        if (tid == 0) {
            req_counts[r] = 0;
            req_uses_staging[r] = 0;
        }
        return;
    }

    const int num_staged_pages = (num_host_cols < staging_pages_per_req)
        ? num_host_cols
        : staging_pages_per_req;

    // Clear shared-memory hash keys (64 KiB) and slot table (32 KiB).
    int4 empty4 = make_int4(kEmptyKey, kEmptyKey, kEmptyKey, kEmptyKey);
    int4* h_keys4 = reinterpret_cast<int4*>(h_keys);
    for (int i = tid; i < (kHashSize / 4); i += blockDim.x) {
        h_keys4[i] = empty4;
    }
    int4* h_slots4 = reinterpret_cast<int4*>(h_slots);
    for (int i = tid; i < (kHashSize / 8); i += blockDim.x) {
        h_slots4[i] = empty4;
    }
    // Overwrite only the M host columns chosen as staging aliases; all VRAM and
    // boundary-page columns remain intact in sbt_row.
    const int req_first_page = first_page + r * staging_pages_per_req;
    for (int k = tid; k < num_staged_pages; k += blockDim.x) {
        sbt_row[s_host_cols[k]] = req_first_page + k;
    }
    __syncthreads();

    // Deduplicate ONLY host-resident selected positions strictly below safe_host_col_limit.
    // VRAM rows and boundary-page rows keep their original logical position unchanged.
    int32_t* src_out = src_phys_rows + static_cast<int64_t>(r) * staging_slots_per_req;
    for (int qr = q_start; qr < q_end; ++qr) {
        const int64_t qpos = query_positions[qr];
        const int32_t* sel_row = selected_positions + static_cast<int64_t>(qr) * k_sel;
        int32_t* dst_row = staged_selected_positions + static_cast<int64_t>(qr) * k_sel;
        for (int c = tid; c < k_sel; c += blockDim.x) {
            const int32_t lp = sel_row[c];
            if (lp < 0 || static_cast<int64_t>(lp) > qpos) {
                dst_row[c] = -1;
                continue;
            }
            const int32_t page_col = lp >> 6;
            if (page_col >= table_width) {
                dst_row[c] = -1;
                continue;
            }
            const int32_t pp = bt_row[page_col];
            if (pp < 0) {
                dst_row[c] = -1;
                continue;
            }
            if (pp < device_pages || page_col >= safe_host_col_limit) {
                dst_row[c] = lp;
                continue;
            }
            uint32_t idx = hash_pos(lp) & kHashMask;
            int32_t assigned = -1;
            while (true) {
                int32_t cur = h_keys[idx];
                if (cur == lp) {
                    int32_t s;
                    do {
                        s = static_cast<int32_t>(*(volatile int16_t*)&h_slots[idx]);
                    } while (s < 0);
                    assigned = s;
                    break;
                }
                if (cur == kEmptyKey) {
                    int32_t prev = atomicCAS(&h_keys[idx], kEmptyKey, lp);
                    if (prev == kEmptyKey) {
                        int32_t s = atomicAdd(&s_count, 1);
                        if (s < staging_slots_per_req && (s >> 6) < num_staged_pages) {
                            src_out[s] = (pp << 6) | (lp & 63);
                            *(volatile int16_t*)&h_slots[idx] = static_cast<int16_t>(s);
                            assigned = s;
                        } else {
                            *(volatile int16_t*)&h_slots[idx] = static_cast<int16_t>(0);
                            assigned = -1;
                        }
                        break;
                    }
                    if (prev == lp) {
                        int32_t s;
                        do {
                            s = static_cast<int32_t>(*(volatile int16_t*)&h_slots[idx]);
                        } while (s < 0);
                        assigned = s;
                        break;
                    }
                }
                idx = (idx + 1u) & kHashMask;
            }
            if (assigned >= 0 && (assigned >> 6) < num_staged_pages) {
                dst_row[c] = (s_host_cols[assigned >> 6] << 6) | (assigned & 63);
            } else {
                dst_row[c] = -1;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int32_t max_slots = num_staged_pages * 64;
        const int32_t count = s_count;
        const int32_t clamped = (count < max_slots) ? count : max_slots;
        req_counts[r] = clamped;
        req_uses_staging[r] = (clamped > 0) ? 1 : 0;
    }
}

// One warp (32 threads) copies one 512-byte K row and one 512-byte V row using uint4 (16 B/thread).
__global__ void gather_selected_kv_rows_kernel(
    uint4* __restrict__ main_k,
    uint4* __restrict__ main_v,
    const int32_t* __restrict__ src_phys_rows,
    const int32_t* __restrict__ req_counts,
    int first_page,
    int staging_pages_per_req,
    int staging_slots_per_req
) {
    const int r = blockIdx.y;
    const int count = req_counts[r];
    if (count <= 0) return;
    const int lane = threadIdx.x & 31;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int32_t* src_row = src_phys_rows + static_cast<int64_t>(r) * staging_slots_per_req;
    const int64_t dst_base = static_cast<int64_t>(first_page + r * staging_pages_per_req) << 6;

    for (int s = warp_id; s < count; s += total_warps) {
        const int64_t src_idx = (static_cast<int64_t>(src_row[s]) << 5) + lane;
        const int64_t dst_idx = ((dst_base + s) << 5) + lane;
        uint4 kv = main_k[src_idx];
        uint4 vv = main_v[src_idx];
        main_k[dst_idx] = kv;
        main_v[dst_idx] = vv;
    }
}

// Request-ID driven planner for Sparse MQA (e.g., Mistral 5) with safe overflow fallback.
// Keeps hash load factor <= 75% (max_slots <= 192 * 64 = 12,288 in kHashSize = 16,384).
static constexpr int kMaxMqaStagingPagesPerReq = 192;
static constexpr int kMaxMqaTokens = 64;

__global__ void plan_selected_rows_by_req_id_kernel(
    const int32_t* __restrict__ selected_positions,   // [tokens, k_sel]
    const int64_t* __restrict__ query_positions,      // [tokens]
    const int32_t* __restrict__ request_ids,          // [tokens]
    const int32_t* __restrict__ main_block_table,     // [max_batch, table_width]
    int32_t* __restrict__ staged_selected_positions,  // [tokens, k_sel]
    int32_t* __restrict__ staged_block_table,         // [max_batch, table_width]
    int32_t* __restrict__ src_phys_rows,              // [max_batch, staging_slots_per_req]
    int32_t* __restrict__ req_counts,                 // [max_batch]
    int32_t* __restrict__ req_uses_staging,           // [max_batch]
    const int64_t* __restrict__ device_pages_ptr,     // [1]
    int tokens,
    int table_width,
    int k_sel,
    int first_page,
    int staging_pages_per_req,
    int staging_slots_per_req
) {
    extern __shared__ uint8_t smem_raw[];
    int32_t* h_keys = reinterpret_cast<int32_t*>(smem_raw);                    // 64 KiB
    int16_t* h_slots = reinterpret_cast<int16_t*>(smem_raw + kHashSize * 4);   // 32 KiB
    __shared__ int32_t s_host_cols[kMaxMqaStagingPagesPerReq];
    __shared__ int32_t s_qrows[kMaxMqaTokens];
    __shared__ int32_t s_num_q;
    __shared__ int32_t s_num_host_cols;
    __shared__ int32_t s_count;
    __shared__ int32_t s_used_cols;
    __shared__ int32_t s_safe_host_col_limit;
    __shared__ int32_t s_width_ok;
    __shared__ int32_t s_overflow;

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t device_pages = *device_pages_ptr;

    if (tid == 0) {
        s_count = 0;
        s_num_host_cols = 0;
        s_overflow = 0;
        int nq = 0;
        int64_t min_qpos = INT64_MAX;
        int64_t max_qpos = -1;
        for (int qr = 0; qr < tokens; ++qr) {
            if (request_ids[qr] == r) {
                const int64_t qp = query_positions[qr];
                if (qp >= 0) {
                    if (nq < kMaxMqaTokens) {
                        s_qrows[nq] = qr;
                    }
                    ++nq;
                    if (qp < min_qpos) min_qpos = qp;
                    if (qp > max_qpos) max_qpos = qp;
                }
            }
        }
        s_num_q = nq;
        s_width_ok = (nq > 0 && nq <= 8 && nq <= kMaxMqaTokens) ? 1 : 0;
        if (max_qpos >= 0) {
            int32_t used = static_cast<int32_t>((max_qpos >> 6) + 1);
            s_used_cols = (used < table_width) ? used : table_width;
            int32_t safe_lim = static_cast<int32_t>(min_qpos >> 6);
            if (safe_lim < 0) safe_lim = 0;
            s_safe_host_col_limit = (safe_lim < table_width) ? safe_lim : table_width;
        } else {
            s_used_cols = 0;
            s_safe_host_col_limit = 0;
        }
    }
    __syncthreads();

    const int num_q = s_num_q;
    if (num_q <= 0) {
        if (tid == 0) {
            req_counts[r] = 0;
            req_uses_staging[r] = 0;
        }
        return;
    }

    const int32_t* bt_row = main_block_table + static_cast<int64_t>(r) * table_width;
    int32_t* sbt_row = staged_block_table + static_cast<int64_t>(r) * table_width;
    const int used_cols = s_used_cols;
    const int safe_host_col_limit = s_safe_host_col_limit;
    const int capped_pages = (staging_pages_per_req < kMaxMqaStagingPagesPerReq)
        ? staging_pages_per_req
        : kMaxMqaStagingPagesPerReq;

    for (int p = tid; p < used_cols; p += blockDim.x) {
        const int32_t pp = bt_row[p];
        sbt_row[p] = pp;
        if (s_width_ok && p < safe_host_col_limit && pp >= device_pages) {
            const int32_t slot = atomicAdd(&s_num_host_cols, 1);
            if (slot < capped_pages) {
                s_host_cols[slot] = p;
            }
        }
    }
    __syncthreads();

    const int num_host_cols = s_num_host_cols;
    if (!s_width_ok || num_host_cols == 0) {
        const int copy_q = (num_q < kMaxMqaTokens) ? num_q : kMaxMqaTokens;
        for (int j = 0; j < copy_q; ++j) {
            const int qr = s_qrows[j];
            const int32_t* src_s = selected_positions + static_cast<int64_t>(qr) * k_sel;
            int32_t* dst_s = staged_selected_positions + static_cast<int64_t>(qr) * k_sel;
            for (int c = tid; c < k_sel; c += blockDim.x) {
                dst_s[c] = src_s[c];
            }
        }
        if (tid == 0) {
            req_counts[r] = 0;
            req_uses_staging[r] = 0;
        }
        return;
    }

    const int num_staged_pages = (num_host_cols < capped_pages) ? num_host_cols : capped_pages;
    const int max_slots = num_staged_pages * 64;

    int4 empty4 = make_int4(kEmptyKey, kEmptyKey, kEmptyKey, kEmptyKey);
    int4* h_keys4 = reinterpret_cast<int4*>(h_keys);
    for (int i = tid; i < (kHashSize / 4); i += blockDim.x) {
        h_keys4[i] = empty4;
    }
    int4* h_slots4 = reinterpret_cast<int4*>(h_slots);
    for (int i = tid; i < (kHashSize / 8); i += blockDim.x) {
        h_slots4[i] = empty4;
    }
    const int req_first_page = first_page + r * staging_pages_per_req;
    for (int k = tid; k < num_staged_pages; k += blockDim.x) {
        sbt_row[s_host_cols[k]] = req_first_page + k;
    }
    __syncthreads();

    int32_t* src_out = src_phys_rows + static_cast<int64_t>(r) * staging_slots_per_req;
    for (int j = 0; j < num_q; ++j) {
        if (*(volatile int32_t*)&s_overflow) break;
        const int qr = s_qrows[j];
        const int64_t qpos = query_positions[qr];
        const int32_t* sel_row = selected_positions + static_cast<int64_t>(qr) * k_sel;
        int32_t* dst_row = staged_selected_positions + static_cast<int64_t>(qr) * k_sel;
        for (int c = tid; c < k_sel; c += blockDim.x) {
            if (*(volatile int32_t*)&s_overflow) break;
            const int32_t lp = sel_row[c];
            if (lp < 0 || static_cast<int64_t>(lp) > qpos) {
                dst_row[c] = -1;
                continue;
            }
            const int32_t page_col = lp >> 6;
            if (page_col >= table_width) {
                dst_row[c] = -1;
                continue;
            }
            const int32_t pp = bt_row[page_col];
            if (pp < 0) {
                dst_row[c] = -1;
                continue;
            }
            if (pp < device_pages || page_col >= safe_host_col_limit) {
                dst_row[c] = lp;
                continue;
            }
            uint32_t idx = hash_pos(lp) & kHashMask;
            int32_t assigned = -1;
            while (true) {
                if (*(volatile int32_t*)&s_overflow) break;
                int32_t cur = h_keys[idx];
                if (cur == lp) {
                    int32_t s;
                    do {
                        if (*(volatile int32_t*)&s_overflow) {
                            s = -1;
                            break;
                        }
                        s = static_cast<int32_t>(*(volatile int16_t*)&h_slots[idx]);
                    } while (s < 0);
                    assigned = s;
                    break;
                }
                if (cur == kEmptyKey) {
                    int32_t prev = atomicCAS(&h_keys[idx], kEmptyKey, lp);
                    if (prev == kEmptyKey) {
                        int32_t s = atomicAdd(&s_count, 1);
                        if (s < max_slots && s < staging_slots_per_req) {
                            src_out[s] = (pp << 6) | (lp & 63);
                            *(volatile int16_t*)&h_slots[idx] = static_cast<int16_t>(s);
                            assigned = s;
                        } else {
                            *(volatile int16_t*)&h_slots[idx] = static_cast<int16_t>(0);
                            atomicExch(&s_overflow, 1);
                            assigned = -1;
                        }
                        break;
                    }
                    if (prev == lp) {
                        int32_t s;
                        do {
                            if (*(volatile int32_t*)&s_overflow) {
                                s = -1;
                                break;
                            }
                            s = static_cast<int32_t>(*(volatile int16_t*)&h_slots[idx]);
                        } while (s < 0);
                        assigned = s;
                        break;
                    }
                }
                idx = (idx + 1u) & kHashMask;
            }
            if (assigned >= 0 && (assigned >> 6) < num_staged_pages) {
                dst_row[c] = (s_host_cols[assigned >> 6] << 6) | (assigned & 63);
            } else {
                dst_row[c] = -1;
            }
        }
    }
    __syncthreads();

    if (s_overflow || s_count > max_slots) {
        for (int k = tid; k < num_staged_pages; k += blockDim.x) {
            const int p = s_host_cols[k];
            sbt_row[p] = bt_row[p];
        }
        for (int j = 0; j < num_q; ++j) {
            const int qr = s_qrows[j];
            const int32_t* src_s = selected_positions + static_cast<int64_t>(qr) * k_sel;
            int32_t* dst_s = staged_selected_positions + static_cast<int64_t>(qr) * k_sel;
            for (int c = tid; c < k_sel; c += blockDim.x) {
                dst_s[c] = src_s[c];
            }
        }
        if (tid == 0) {
            req_counts[r] = 0;
            req_uses_staging[r] = 0;
        }
        return;
    }

    if (tid == 0) {
        const int32_t count = s_count;
        req_counts[r] = count;
        req_uses_staging[r] = (count > 0) ? 1 : 0;
    }
}

// One warp (32 threads) copies one FP8 block-128 MQA token row:
// lanes 0..15 copy K (256 B = 16 uint4s), lanes 16..31 copy V (256 B = 16 uint4s),
// lane 0 copies key_scales (8 B = uint2), lane 16 copies value_scales (8 B = uint2).
__global__ void gather_selected_kv_rows_mqa_block128_kernel(
    uint4* __restrict__ key_cache,
    uint4* __restrict__ value_cache,
    uint2* __restrict__ key_scales,
    uint2* __restrict__ value_scales,
    const int32_t* __restrict__ src_phys_rows,
    const int32_t* __restrict__ req_counts,
    int first_page,
    int staging_pages_per_req,
    int staging_slots_per_req
) {
    const int r = blockIdx.y;
    const int count = req_counts[r];
    if (count <= 0) return;
    const int lane = threadIdx.x & 31;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int32_t* src_row = src_phys_rows + static_cast<int64_t>(r) * staging_slots_per_req;
    const int64_t dst_base = static_cast<int64_t>(first_page + r * staging_pages_per_req) << 6;

    for (int s = warp_id; s < count; s += total_warps) {
        const int64_t src_tok = static_cast<int64_t>(src_row[s]);
        const int64_t dst_tok = dst_base + s;
        if (lane < 16) {
            key_cache[(dst_tok << 4) + lane] = key_cache[(src_tok << 4) + lane];
            if (lane == 0) {
                key_scales[dst_tok] = key_scales[src_tok];
            }
        } else {
            const int vlane = lane - 16;
            value_cache[(dst_tok << 4) + vlane] = value_cache[(src_tok << 4) + vlane];
            if (vlane == 0) {
                value_scales[dst_tok] = value_scales[src_tok];
            }
        }
    }
}

void prepare_selected_row_staging_kernel() {
    constexpr int smem_bytes = kHashSize * 6;
    cudaError_t err = cudaFuncSetAttribute(
        plan_selected_rows_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_bytes
    );
    TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute(plan_selected_rows_kernel) failed: ", cudaGetErrorString(err));
    err = cudaFuncSetAttribute(
        plan_selected_rows_by_req_id_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_bytes
    );
    TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute(plan_selected_rows_by_req_id_kernel) failed: ", cudaGetErrorString(err));
}

void launch_plan_selected_rows(
    torch::Tensor selected_positions,
    torch::Tensor query_positions,
    torch::Tensor query_start_loc,
    torch::Tensor main_block_table,
    torch::Tensor staged_selected_positions,
    torch::Tensor staged_block_table,
    torch::Tensor src_phys_rows,
    torch::Tensor req_counts,
    torch::Tensor req_uses_staging,
    torch::Tensor device_pages,
    int64_t first_page,
    int64_t staging_pages_per_req
) {
    constexpr int smem_bytes = kHashSize * 6;
    const int max_batch = static_cast<int>(main_block_table.size(0));
    const int table_width = static_cast<int>(main_block_table.size(1));
    const int k_sel = static_cast<int>(selected_positions.size(1));
    const int staging_slots_per_req = static_cast<int>(staging_pages_per_req * 64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    plan_selected_rows_kernel<<<max_batch, 256, smem_bytes, stream>>>(
        selected_positions.data_ptr<int32_t>(),
        query_positions.data_ptr<int64_t>(),
        query_start_loc.data_ptr<int32_t>(),
        main_block_table.data_ptr<int32_t>(),
        staged_selected_positions.data_ptr<int32_t>(),
        staged_block_table.data_ptr<int32_t>(),
        src_phys_rows.data_ptr<int32_t>(),
        req_counts.data_ptr<int32_t>(),
        req_uses_staging.data_ptr<int32_t>(),
        device_pages.data_ptr<int64_t>(),
        table_width, k_sel, static_cast<int>(first_page),
        static_cast<int>(staging_pages_per_req), staging_slots_per_req
    );
}

void launch_gather_selected_kv_rows(
    torch::Tensor main_k,
    torch::Tensor main_v,
    torch::Tensor src_phys_rows,
    torch::Tensor req_counts,
    int64_t first_page,
    int64_t staging_pages_per_req,
    int64_t ctas_per_req
) {
    const int max_batch = static_cast<int>(req_counts.size(0));
    const int staging_slots_per_req = static_cast<int>(staging_pages_per_req * 64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(static_cast<unsigned>(ctas_per_req), static_cast<unsigned>(max_batch));
    gather_selected_kv_rows_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<uint4*>(main_k.data_ptr()),
        reinterpret_cast<uint4*>(main_v.data_ptr()),
        src_phys_rows.data_ptr<int32_t>(),
        req_counts.data_ptr<int32_t>(),
        static_cast<int>(first_page),
        static_cast<int>(staging_pages_per_req),
        staging_slots_per_req
    );
}

void launch_plan_selected_rows_by_req_id(
    torch::Tensor selected_positions,
    torch::Tensor query_positions,
    torch::Tensor request_ids,
    torch::Tensor main_block_table,
    torch::Tensor staged_selected_positions,
    torch::Tensor staged_block_table,
    torch::Tensor src_phys_rows,
    torch::Tensor req_counts,
    torch::Tensor req_uses_staging,
    torch::Tensor device_pages,
    int64_t first_page,
    int64_t staging_pages_per_req
) {
    constexpr int smem_bytes = kHashSize * 6;
    const int tokens = static_cast<int>(selected_positions.size(0));
    const int max_batch = static_cast<int>(main_block_table.size(0));
    const int table_width = static_cast<int>(main_block_table.size(1));
    const int k_sel = static_cast<int>(selected_positions.size(1));
    const int staging_slots_per_req = static_cast<int>(staging_pages_per_req * 64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    plan_selected_rows_by_req_id_kernel<<<max_batch, 256, smem_bytes, stream>>>(
        selected_positions.data_ptr<int32_t>(),
        query_positions.data_ptr<int64_t>(),
        request_ids.data_ptr<int32_t>(),
        main_block_table.data_ptr<int32_t>(),
        staged_selected_positions.data_ptr<int32_t>(),
        staged_block_table.data_ptr<int32_t>(),
        src_phys_rows.data_ptr<int32_t>(),
        req_counts.data_ptr<int32_t>(),
        req_uses_staging.data_ptr<int32_t>(),
        device_pages.data_ptr<int64_t>(),
        tokens, table_width, k_sel, static_cast<int>(first_page),
        static_cast<int>(staging_pages_per_req), staging_slots_per_req
    );
}

void launch_gather_selected_kv_rows_mqa_block128(
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor key_scales,
    torch::Tensor value_scales,
    torch::Tensor src_phys_rows,
    torch::Tensor req_counts,
    int64_t first_page,
    int64_t staging_pages_per_req,
    int64_t ctas_per_req
) {
    const int max_batch = static_cast<int>(req_counts.size(0));
    const int staging_slots_per_req = static_cast<int>(staging_pages_per_req * 64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(static_cast<unsigned>(ctas_per_req), static_cast<unsigned>(max_batch));
    gather_selected_kv_rows_mqa_block128_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<uint4*>(key_cache.data_ptr()),
        reinterpret_cast<uint4*>(value_cache.data_ptr()),
        reinterpret_cast<uint2*>(key_scales.data_ptr()),
        reinterpret_cast<uint2*>(value_scales.data_ptr()),
        src_phys_rows.data_ptr<int32_t>(),
        req_counts.data_ptr<int32_t>(),
        static_cast<int>(first_page),
        static_cast<int>(staging_pages_per_req),
        staging_slots_per_req
    );
}
"""

_CPP_SRC = r"""
void prepare_selected_row_staging_kernel();
void launch_plan_selected_rows(
    torch::Tensor selected_positions, torch::Tensor query_positions, torch::Tensor query_start_loc,
    torch::Tensor main_block_table, torch::Tensor staged_selected_positions,
    torch::Tensor staged_block_table, torch::Tensor src_phys_rows, torch::Tensor req_counts,
    torch::Tensor req_uses_staging, torch::Tensor device_pages, int64_t first_page,
    int64_t staging_pages_per_req);
void launch_gather_selected_kv_rows(
    torch::Tensor main_k, torch::Tensor main_v, torch::Tensor src_phys_rows,
    torch::Tensor req_counts, int64_t first_page, int64_t staging_pages_per_req,
    int64_t ctas_per_req);
void launch_plan_selected_rows_by_req_id(
    torch::Tensor selected_positions, torch::Tensor query_positions, torch::Tensor request_ids,
    torch::Tensor main_block_table, torch::Tensor staged_selected_positions,
    torch::Tensor staged_block_table, torch::Tensor src_phys_rows, torch::Tensor req_counts,
    torch::Tensor req_uses_staging, torch::Tensor device_pages, int64_t first_page,
    int64_t staging_pages_per_req);
void launch_gather_selected_kv_rows_mqa_block128(
    torch::Tensor key_cache, torch::Tensor value_cache, torch::Tensor key_scales,
    torch::Tensor value_scales, torch::Tensor src_phys_rows, torch::Tensor req_counts,
    int64_t first_page, int64_t staging_pages_per_req, int64_t ctas_per_req);
"""

_EXT = None


def _load_extension():
    global _EXT
    if _EXT is not None:
        return _EXT
    build_dir = None
    candidate = Path("/out/kernel-cache/selected_row_staging")
    if candidate.parent.is_dir() and os.access(candidate.parent, os.W_OK):
        candidate.mkdir(parents=True, exist_ok=True)
        build_dir = str(candidate)
    _EXT = load_inline(
        name="flare_selected_row_staging_v3",
        cpp_sources=[_CPP_SRC],
        cuda_sources=[_CUDA_SRC],
        functions=[
            "prepare_selected_row_staging_kernel",
            "launch_plan_selected_rows",
            "launch_gather_selected_kv_rows",
            "launch_plan_selected_rows_by_req_id",
            "launch_gather_selected_kv_rows_mqa_block128",
        ],
        extra_cuda_cflags=["-O3"],
        build_directory=build_dir,
        verbose=False,
    )
    return _EXT


class PreparedSelectedRowStaging:
    """Fixed-address CUDA-graph-capturable unique-row host KV staging for QSA decode."""

    def __init__(
        self,
        staging: HistoryStaging,
        *,
        batch: int,
        table_width: int,
        tokens: int,
        k_sel: int,
        staging_pages_per_req: int,
        device: torch.device,
        ctas_per_req: int = _DEFAULT_CTAS_PER_REQ,
    ) -> None:
        if staging.device_pages.numel() != 1 or staging.device_pages.dtype != torch.int64:
            raise ValueError("selected-row staging requires an int64 device-page scalar")
        if batch <= 0 or table_width <= 0 or tokens <= 0 or k_sel <= 0 or staging_pages_per_req <= 0:
            raise ValueError("selected-row staging dimensions must be positive")
        staging_slots_per_req = staging_pages_per_req * 64
        if staging_slots_per_req > _MAX_STAGING_SLOTS_PER_REQ:
            raise ValueError(
                f"selected-row staging slots per request ({staging_slots_per_req}) "
                f"exceed hash-table capacity limit ({_MAX_STAGING_SLOTS_PER_REQ})"
            )
        if staging.pages < batch * staging_pages_per_req:
            raise ValueError("HistoryStaging capacity does not cover selected-row staging")
        self.ext = _load_extension()
        # Configure dynamic shared memory attribute before CUDA graph capture.
        self.ext.prepare_selected_row_staging_kernel()

        self.first_page = staging.first
        self.device_pages = staging.device_pages
        self.staging_pages_per_req = staging_pages_per_req
        self.staging_slots_per_req = staging_slots_per_req
        self.batch = batch
        self.table_width = table_width
        self.tokens = tokens
        self.k_sel = k_sel
        self.ctas_per_req = ctas_per_req

        shared = _SHARED_WORKSPACES.get(staging.device_pages)
        if shared is None:
            src_phys_rows_flat = persistent_empty(
                (_SHARED_WORKSPACE_MAX_BATCH * _MAX_STAGING_SLOTS_PER_REQ,), torch.int32, device
            )
            staged_block_table_flat = persistent_empty(
                (_SHARED_WORKSPACE_MAX_BATCH * max(table_width, _SHARED_WORKSPACE_MIN_TABLE_WIDTH),),
                torch.int32,
                device,
            )
            staged_block_table_flat.fill_(-1)
            staged_selected_positions_flat = persistent_empty(
                (_SHARED_WORKSPACE_MAX_TOKENS * max(k_sel, _SHARED_WORKSPACE_MIN_K_SEL),),
                torch.int32,
                device,
            )
            staged_selected_positions_flat.fill_(-1)
            req_counts_flat = persistent_empty((_SHARED_WORKSPACE_MAX_BATCH,), torch.int32, device)
            req_counts_flat.zero_()
            req_uses_staging_flat = persistent_empty((_SHARED_WORKSPACE_MAX_BATCH,), torch.int32, device)
            req_uses_staging_flat.zero_()
            shared = (
                src_phys_rows_flat,
                staged_block_table_flat,
                staged_selected_positions_flat,
                req_counts_flat,
                req_uses_staging_flat,
            )
            _SHARED_WORKSPACES[staging.device_pages] = shared

        (
            src_phys_rows_flat,
            staged_block_table_flat,
            staged_selected_positions_flat,
            req_counts_flat,
            req_uses_staging_flat,
        ) = shared
        if (
            src_phys_rows_flat.device == device
            and batch <= _SHARED_WORKSPACE_MAX_BATCH
            and batch * staging_slots_per_req <= src_phys_rows_flat.numel()
            and batch * table_width <= staged_block_table_flat.numel()
            and tokens * k_sel <= staged_selected_positions_flat.numel()
        ):
            self.staged_block_table = staged_block_table_flat[: batch * table_width].view(batch, table_width)
            self.staged_selected_positions = staged_selected_positions_flat[: tokens * k_sel].view(tokens, k_sel)
            self.src_phys_rows = src_phys_rows_flat[: batch * staging_slots_per_req].view(batch, staging_slots_per_req)
            self.req_counts = req_counts_flat[:batch]
            self.req_uses_staging = req_uses_staging_flat[:batch]
        else:
            self.staged_block_table = persistent_empty((batch, table_width), torch.int32, device)
            self.staged_block_table.fill_(-1)
            self.staged_selected_positions = persistent_empty((tokens, k_sel), torch.int32, device)
            self.staged_selected_positions.fill_(-1)
            self.src_phys_rows = persistent_empty((batch, staging_slots_per_req), torch.int32, device)
            self.req_counts = persistent_empty((batch,), torch.int32, device)
            self.req_counts.zero_()
            self.req_uses_staging = persistent_empty((batch,), torch.int32, device)
            self.req_uses_staging.zero_()

    def __call__(
        self,
        main_k: torch.Tensor,
        main_v: torch.Tensor,
        main_block_table: torch.Tensor,
        selected_positions: torch.Tensor,
        query_positions: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.ext.launch_plan_selected_rows(
            selected_positions,
            query_positions,
            query_start_loc,
            main_block_table,
            self.staged_selected_positions,
            self.staged_block_table,
            self.src_phys_rows,
            self.req_counts,
            self.req_uses_staging,
            self.device_pages,
            self.first_page,
            self.staging_pages_per_req,
        )
        self.ext.launch_gather_selected_kv_rows(
            main_k,
            main_v,
            self.src_phys_rows,
            self.req_counts,
            self.first_page,
            self.staging_pages_per_req,
            self.ctas_per_req,
        )
        return self.staged_block_table, self.staged_selected_positions


@torch.library.custom_op(
    "flare::selected_row_staging_mqa",
    mutates_args=(
        "key_cache",
        "value_cache",
        "key_scales",
        "value_scales",
        "staged_block_table",
        "staged_selected_positions",
    ),
)
def _selected_row_staging_mqa(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    main_block_table: torch.Tensor,
    selected_positions: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    staged_block_table: torch.Tensor,
    staged_selected_positions: torch.Tensor,
    handle: int,
) -> None:
    ctx = _MQA_CONTEXTS[handle]
    ctx._launch(
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        main_block_table,
        selected_positions,
        request_ids,
        query_positions,
        staged_block_table,
        staged_selected_positions,
    )


@_selected_row_staging_mqa.register_fake
def _fake_selected_row_staging_mqa(
    key_cache,
    value_cache,
    key_scales,
    value_scales,
    main_block_table,
    selected_positions,
    request_ids,
    query_positions,
    staged_block_table,
    staged_selected_positions,
    handle,
):
    pass


class PreparedMQASelectedRowStaging:
    """Host-only selected-row staging for FP8 block-128 Sparse MQA (n_kv_heads=1, head_dim=256)."""

    def __init__(
        self,
        staging: HistoryStaging,
        *,
        batch: int,
        table_width: int,
        tokens: int,
        k_sel: int,
        staging_pages_per_req: int,
        device: torch.device,
        ctas_per_req: int = _DEFAULT_CTAS_PER_REQ,
    ) -> None:
        if staging.device_pages.numel() != 1 or staging.device_pages.dtype != torch.int64:
            raise ValueError("MQA selected-row staging requires an int64 device-page scalar")
        if batch <= 0 or table_width <= 0 or tokens <= 0 or k_sel <= 0 or staging_pages_per_req <= 0:
            raise ValueError("MQA selected-row staging dimensions must be positive")
        if tokens > 64:
            raise ValueError(f"MQA selected-row staging supports at most 64 tokens, got {tokens}")
        if staging_pages_per_req > _MQA_MAX_STAGING_PAGES_PER_REQ:
            raise ValueError(
                f"MQA staging pages per request ({staging_pages_per_req}) "
                f"exceed hash load-factor cap ({_MQA_MAX_STAGING_PAGES_PER_REQ})"
            )
        if staging.pages < batch * staging_pages_per_req:
            raise ValueError("HistoryStaging capacity does not cover MQA selected-row staging")
        self.ext = _load_extension()
        self.ext.prepare_selected_row_staging_kernel()

        self.first_page = staging.first
        self.device_pages = staging.device_pages
        self.staging_pages_per_req = staging_pages_per_req
        self.staging_slots_per_req = staging_pages_per_req * 64
        self.batch = batch
        self.table_width = table_width
        self.tokens = tokens
        self.k_sel = k_sel
        self.ctas_per_req = ctas_per_req

        shared = _MQA_SHARED_WORKSPACES.get(staging.device_pages)
        if shared is None:
            max_slots = _MQA_MAX_STAGING_PAGES_PER_REQ * 64
            src_phys_rows_flat = persistent_empty(
                (_MQA_SHARED_MAX_BATCH * max_slots,), torch.int32, device
            )
            staged_block_table_flat = persistent_empty(
                (_MQA_SHARED_MAX_BATCH * max(table_width, _MQA_SHARED_MIN_TABLE_WIDTH),),
                torch.int32,
                device,
            )
            staged_block_table_flat.fill_(-1)
            staged_selected_positions_flat = persistent_empty(
                (_MQA_SHARED_MAX_TOKENS * max(k_sel, _MQA_SHARED_MIN_K_SEL),),
                torch.int32,
                device,
            )
            staged_selected_positions_flat.fill_(-1)
            req_counts_flat = persistent_empty((_MQA_SHARED_MAX_BATCH,), torch.int32, device)
            req_counts_flat.zero_()
            req_uses_staging_flat = persistent_empty((_MQA_SHARED_MAX_BATCH,), torch.int32, device)
            req_uses_staging_flat.zero_()
            shared = (
                src_phys_rows_flat,
                staged_block_table_flat,
                staged_selected_positions_flat,
                req_counts_flat,
                req_uses_staging_flat,
            )
            _MQA_SHARED_WORKSPACES[staging.device_pages] = shared

        (
            src_phys_rows_flat,
            staged_block_table_flat,
            staged_selected_positions_flat,
            req_counts_flat,
            req_uses_staging_flat,
        ) = shared
        if (
            src_phys_rows_flat.device == device
            and batch <= _MQA_SHARED_MAX_BATCH
            and batch * self.staging_slots_per_req <= src_phys_rows_flat.numel()
            and batch * table_width <= staged_block_table_flat.numel()
            and tokens * k_sel <= staged_selected_positions_flat.numel()
        ):
            self.staged_block_table = staged_block_table_flat[: batch * table_width].view(batch, table_width)
            self.staged_selected_positions = staged_selected_positions_flat[: tokens * k_sel].view(tokens, k_sel)
            self.src_phys_rows = src_phys_rows_flat[: batch * self.staging_slots_per_req].view(
                batch, self.staging_slots_per_req
            )
            self.req_counts = req_counts_flat[:batch]
            self.req_uses_staging = req_uses_staging_flat[:batch]
        else:
            self.staged_block_table = persistent_empty((batch, table_width), torch.int32, device)
            self.staged_block_table.fill_(-1)
            self.staged_selected_positions = persistent_empty((tokens, k_sel), torch.int32, device)
            self.staged_selected_positions.fill_(-1)
            self.src_phys_rows = persistent_empty((batch, self.staging_slots_per_req), torch.int32, device)
            self.req_counts = persistent_empty((batch,), torch.int32, device)
            self.req_counts.zero_()
            self.req_uses_staging = persistent_empty((batch,), torch.int32, device)
            self.req_uses_staging.zero_()

        self.handle = next(_MQA_HANDLES)
        _MQA_CONTEXTS[self.handle] = self

    def _launch(
        self,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        key_scales: torch.Tensor,
        value_scales: torch.Tensor,
        main_block_table: torch.Tensor,
        selected_positions: torch.Tensor,
        request_ids: torch.Tensor,
        query_positions: torch.Tensor,
        staged_block_table: torch.Tensor,
        staged_selected_positions: torch.Tensor,
    ) -> None:
        self.ext.launch_plan_selected_rows_by_req_id(
            selected_positions,
            query_positions,
            request_ids,
            main_block_table,
            staged_selected_positions,
            staged_block_table,
            self.src_phys_rows,
            self.req_counts,
            self.req_uses_staging,
            self.device_pages,
            self.first_page,
            self.staging_pages_per_req,
        )
        self.ext.launch_gather_selected_kv_rows_mqa_block128(
            key_cache,
            value_cache,
            key_scales,
            value_scales,
            self.src_phys_rows,
            self.req_counts,
            self.first_page,
            self.staging_pages_per_req,
            self.ctas_per_req,
        )

    def __call__(
        self,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        key_scales: torch.Tensor,
        value_scales: torch.Tensor,
        main_block_table: torch.Tensor,
        selected_positions: torch.Tensor,
        request_ids: torch.Tensor,
        query_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _selected_row_staging_mqa(
            key_cache,
            value_cache,
            key_scales,
            value_scales,
            main_block_table,
            selected_positions,
            request_ids,
            query_positions,
            self.staged_block_table,
            self.staged_selected_positions,
            self.handle,
        )
        return self.staged_block_table, self.staged_selected_positions


__all__ = ["PreparedMQASelectedRowStaging", "PreparedSelectedRowStaging"]
