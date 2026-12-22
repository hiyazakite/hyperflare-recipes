## KV-Staging Fork (`kv-staging`)

This fork of `local-inference-lab/hyperflare-recipes` pairs with
[`hiyazakite/hyperflare-inference`](https://github.com/hiyazakite/hyperflare-inference)
(`kv-staging` branch) to keep sparse prefill and decode throughput high under
`--kv-cache-extend` when KV cache spills from VRAM into host RAM.

### Recipe and component changes in this repository

- **Whole-page prefill history staging (`hyperflare_recipes/components/staged_history.py`):**
  copies each prefilling request's host-resident KV pages into the declared
  `HistoryStaging` VRAM range once per layer and exposes a staged page table to
  attention. Wired for both single-request prefill and per-request mixed prefill
  in `qwen38` and `mistral5` (`attention.py`, `decoder.py`, `mixed.py`).
- **Host-only selected-row decode staging (`hyperflare_recipes/components/selected_row_staging.py`):**
  deduplicates and gathers only host-resident selected token rows inside the
  existing `HistoryStaging` VRAM range without extra VRAM reservations:
  - `PreparedSelectedRowStaging` for `qwen38` FP8 QSA (2 KV heads, `head_dim=256`).
  - `PreparedMQASelectedRowStaging` for `mistral5` FP8 block-128 Sparse MQA
    (1 KV head, `head_dim=256`, FP32 block scales) with width-8 overflow fallback
    and a `torch.compile`-safe custom op.
  - Both share a persistent workspace per `HistoryStaging` via
    `WeakKeyDictionary` and bypass scanning/copies when zero pages spill.
  - CUDA tests (`tests/components/test_selected_row_staging_cuda.py` and
    `tests/components/test_staged_history_cuda.py`) pass 12/12 on SM120 with
    bit-exact parity (`max_diff == 0.0`).
- **Mistral 5 indexer pinning (`hyperflare_recipes/recipes/mistral5/state.py`):**
  pins sparse MQA DSA indexer planes in device memory.
- **Qwen3.8 compatibility on FlashInfer `040a51d9`:**
  - `hyperflare_recipes/recipes/qwen38/weights.py`: accepts, validates,
    forwards, and pads `row_alignment` in `QwenWeightLoader._load_nvfp4_group`.
  - `hyperflare_recipes/recipes/qwen38/ple.py`: routes `PreparedPLE`
    `sequence.short_conv` tuning through `prepare_sequence_binding` so
    multi-candidate tuning receives its required `benchmark_call`.

### Measured SM120 results (paired stack)

Measured on 1× RTX PRO 6000 Blackwell (96 GB, SM120, 300 W) serving exported
cores via `flare run` with `--kv-cache-extend`, paired with
[`hiyazakite/hyperflare-inference`](https://github.com/hiyazakite/hyperflare-inference)
(`kv-staging`) and FlashInfer `040a51d9`:

| Model & export config | Serving cache (`--memory-limit`) | Workload | Prefill | Decode | Key GPU / quality metrics |
|---|---|---|---:|---:|---|
| **Qwen3.8-Flash-Next 512K** (`--expert-scale-compression csf`, vision ON; core `gb202-tp1-202612222159`) | `16,128` VRAM pages (`1,032,192` tok, `+31.9%` vs `12,224` uncompressed) + `54,185` host pages (`-2G`, extend `4500k`) | `C=8 × 32K` (`bench_kv_ram.py`, 384 dec, 0% spill) | `11,715 tok/s` (`+21.5%` vs `9,645` unstaged) | **`717.6 tok/s`** all-8 steady | `b8,w6` `26.35 ms`; `8/8` needle PASS |
| Same Qwen3.8 CSF core | Same | `C=8 × 256K` (`bench_kv_ram.py`, 384 dec) | `10,326 tok/s` | **`469.7 tok/s`** all-8 steady (`+29.8%` vs `361.9` unstaged) | `b8,w6` `38.38 ms`; `0` promotions, `0` preemptions; `8/8` needle PASS |
| Same Qwen3.8 CSF core | Same | `C=8 × 256K` (`bench_c8_decode.py`, seed `c8decode256k`, 1024 dec, ~100% cached) | `201.2s` pure prefill | **`504.1 tok/s`** all-8 agg (`63.0 tok/s` per-req mean) | `b8,w6` `40.65 ms`; MTP acc `51.6%` (`5,032/9,745`) |
| **Mistral 5 Nano 1M** (`--gdp-quantization mxfp8 --draft-head-quantization nvfp4 --mtp-draft-tokens 7 --mtp-local-window 2048`; core `gb202-tp1-202612221958`) | `84,864` VRAM pages (`5,431,296` tok, `+46.5%` vs `57,920` without `--mtp-local-window 2048`) + `40,136` host pages (`-2078M`, extend `8M`) | `C=8 × 950K` (`bench_c8_decode.py`, seed `c8decode950k`, 1024 dec, 100% cached) | `591.3s` (`12,852 tok/s`; vs `850.1s` row-staged, `2,520 tok/s` unstaged) | **`447.8 tok/s`** all-8 agg (`56.0 tok/s` per-req mean; `+32.3%` vs `338.4` baseline, `+11.8%` vs `400.5` row-staged) | MTP acc `54.6%`; `b8,w2` `29.70 ms`, `b8,w4` `39.86 ms` (vs `53.35 ms` baseline) |

**Limitations:** Single-GPU SM120 runs with one measurement per configuration.
Results reflect the combined stack (engine + recipes + FlashInfer `040a51d9` +
export flags listed above). End-to-end `--mixed-prefill` serving with
`mistral5` per-request history staging, compressed-tensors NVFP4
`row_alignment > 1`, multi-rank TP, and SM103/SM121 execution are untested.

---

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Recipes

Official model recipes, reusable PyTorch and b12x/Triton model components, and
qualification drivers for preparing runtime cores served by
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Design principles

- **Embrace PyTorch and FlashInfer/b12x at build time; serve from Rust.**
  Recipes load checkpoints, autotune b12x operators, compile complete forwards,
  and capture CUDA graphs into a runtime core exported by `ignition` and
  `flare_heliopause`. Helios in `NVIDIA/hyperflare-inference` serves that core
  without Python.
- **Build on the model ecosystem.** Reuse canonical Transformers forwards where
  their dataflow fits, and replace only the smallest coherent modules needed for
  layout, state, or execution control.
- **Share reusable execution mechanisms without a rigid framework.** Keep
  model-specific composition in `hyperflare_recipes/recipes/` and reusable
  projections, MoE, attention, MLA, GDN, Mamba, head exchange, offload, and
  speculation blocks in `hyperflare_recipes/components/`.
- **Keep core Flare small and recipe-free.** Core `ignition` in
  `NVIDIA/hyperflare-inference` owns preparation orchestration, planning,
  export, and the 14 Helios-ABI component interfaces; Helios owns scheduling,
  cache storage, and request handling.

## Repository layout

- `hyperflare_recipes/recipes/` — 26 official model recipes (`deepseek4`,
  `deepseek41`, `dots_ocr`, `ergo`, `ergo_parallax`, `gemma4`, `glm53`,
  `inkling2` including `inkling2_mini`, `inkling2_parallax`, `kimi3`, `kimi31`,
  `mimo_v2`, `minimax_m3`, `mistral5`, `muse_glimmer`, `muse_spark`,
  `nemotron_h`, `nemotron_parse`, `ovis_ocr3`, `qwen38` including `qwen4_35b`,
  `qwen38_dense` including `qwen35_dense` and `qwen35_08b`, `step5`).
- `hyperflare_recipes/components/` — reusable b12x, Triton, and CUDA model
  building blocks.
- `hyperflare_recipes/parameters.py`, `hyperflare_recipes/cli.py` — shared
  recipe parameter groups and the `ignition` CLI entrypoint wrapping
  `ignition.cli.main(...)` from `NVIDIA/hyperflare-inference`.
- `hyperflare_recipes/fixtures/`, `hyperflare_recipes/reference/` —
  operator-tuning benchmark fixtures and numerical reference implementations.
- `qualify/`, `tests/`, `scripts/`, `tools/` — model qualification drivers,
  benchmarks, and recipe test suites.
- `docs/` — [model preparation and catalog](docs/model-preparation.md),
  per-family notes in `docs/models/`,
  [recipe development](docs/model-development.md), and
  [commit design review](docs/design-review.md). Shared engine, CLI, runtime,
  and performance documentation lives in
  [`NVIDIA/hyperflare-inference/docs/`](https://github.com/NVIDIA/hyperflare-inference/tree/main/docs).

## Usage

Install dependencies (including `ignition[prepare]` and `flare-heliopause` from
`NVIDIA/hyperflare-inference`) and export a model core:

```sh
uv sync --extra test
.venv/bin/ignition export MODEL --gpus 0
```

Serve the exported core with the native `flare` executable from
`NVIDIA/hyperflare-inference`:

```sh
flare run CORE
```

All core preparation and publishing subcommands (`export`, `debug-serve`,
`bench`, `join`, `convert`, `edit`, `keygen`, `key-password`, `sign`,
`relocate-weights`) are provided by `ignition.cli` and inherited automatically.
See [model preparation and catalog](docs/model-preparation.md) for environment
setup and the official recipe table.

## Building an independent recipe repository

External recipe repositories do not need to merge into Flare or
`hyperflare-recipes`. Depend on `ignition` from `NVIDIA/hyperflare-inference`
(and optionally `hyperflare-recipes` to reuse b12x model components) and expose
a CLI entrypoint calling `ignition.cli.main`:

```python
from pathlib import Path
from ignition.cli import main as ignition_main
from .recipes import RECIPES

def main(argv=None) -> int:
    return ignition_main(
        argv,
        recipes=RECIPES,
        prog="my-recipes",
        source_roots=(("my_recipes", Path(__file__).resolve().parent),),
    )
```

## Licensing and contributions

Project code is licensed under [Apache 2.0](LICENSE). Contributions require the
Developer Certificate of Origin sign-off described in
[CONTRIBUTING.md](CONTRIBUTING.md) and commit design review in
[docs/design-review.md](docs/design-review.md). Third-party attributions are
listed in [NOTICE](NOTICE); upstream terms remain applicable to third-party code
and assets.

The DeepSeek recipe assets retain their
[MIT license](hyperflare_recipes/recipes/deepseek41/assets/LICENSE). Upstream
chat templates are fetched with the model checkpoints and annotated locally
using bundled insertion patches. Gemma uses pinned Google sources, and Kimi K3 /
K3.1 segmented renderers are included as project code. See
[sampling and frontend assets](docs/model-development.md#sampling-and-frontend-assets).
