# FLUX.2 Klein 4B — Local Generate-and-Edit Gradio App Implementation Plan

> **Goal:** Build a fully local, zero-API-cost version of the DataCamp [**FLUX.2 Klein Tutorial: Generate-and-Edit Image App with Gradio**](https://www.datacamp.com/tutorial/flux-2-klein-tutorial) optimized for **low-VRAM consumer GPUs (4 GB+ VRAM, 16 GB+ system RAM)** using verified GGUF quantizations and a low-VRAM-native inference backend so both **text-to-image generation** and **iterative single/multi-reference image editing** run reliably without CUDA OOM crashes.

---

## 1. Target Hardware Profile & Constraints

Designed to run cleanly on entry-level and mid-range consumer hardware (including 4 GB VRAM Turing `sm_75`+ GPUs and laptops without a local C++/CUDA compiler toolchain):

| Resource | Baseline Target | Engineering Impact on This Build |
| :--- | :--- | :--- |
| **GPU / VRAM** | **4 GB+ VRAM** (NVIDIA CUDA 12 `sm_75`+ or Vulkan GPU) | Strict 4 GB VRAM ceiling (minus ~0.4–0.7 GB OS desktop compositor reserve). Older architectures such as Turing (`sm_75`) lack native `bfloat16` Tensor Cores (`fp16` is native; `bf16` falls back or fails). |
| **System RAM** | **16 GB+ RAM** | Comfortably caches all quantized weights (~4.6–5.1 GiB) in RAM for fast stage-wise GPU swapping via `--offload-to-cpu`. |
| **CPU** | Modern 4-core / 8-thread+ x86-64 CPU | Handles RAM offloading and optional CPU VAE/text fallback cleanly. |
| **Storage** | **~6 GB+ free** inside the workspace | Keep all binaries (`bin/`), model weights (`models/`), Hugging Face caches (`.hf_cache/`), and generated outputs (`outputs/`) self-contained inside the project directory rather than filling the user's home/OS drive. |
| **Toolchain** | **Python 3.11+** (no `nvcc`, `cmake`, or C++ compiler required) | Use **prebuilt portable binaries** from official GitHub Releases (CUDA 12 + bundled `cudart` DLLs, or Vulkan). |

---

## 2. Quantization Strategy & Memory Budget (Verified Sizes)

All model repositories below are **public and ungated** (no Hugging Face token required; `black-forest-labs/FLUX.2-klein-4B` is **Apache 2.0**):

### 2.1 Recommended Quantization Stack

| Component | Recommended Quant | Verified Hugging Face Repository & File | Size (GiB / GB) | Rationale for 4 GB VRAM |
| :--- | :--- | :--- | :--- | :--- |
| **Diffusion Model (DiT, 4B distilled)** | **`Q3_K_S`** *(safe 4 GB default)*<br>or **`Q4_K_S`** *(quality upgrade)* | [`unsloth/FLUX.2-klein-4B-GGUF`](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF)<br>• `flux-2-klein-4b-Q3_K_S.gguf`<br>• `flux-2-klein-4b-Q4_K_S.gguf`<br>*(Alternatives: `Q3_K_M`, `Q4_K_M`)* | • `Q3_K_S`: **1.96 GiB** (~2.10 GB)<br>• `Q3_K_M`: **1.98 GiB** (~2.13 GB)<br>• `Q4_K_S`: **2.41 GiB** (~2.59 GB)<br>• `Q4_K_M`: **2.43 GiB** (~2.61 GB) | Start with **`Q3_K_S`** (or **`Q3_K_M`**) so weights (~2.0 GiB) + activations (~1.0–1.3 GiB) stay safely under ~3.4 GiB peak VRAM. Upgrade to **`Q4_K_S`** (2.41 GiB) at `512×512`–`768×768` for sharper fine textures and typography. |
| **Text Encoder (Qwen3-4B)** | **`Q4_K_M`** *(sweet spot)* | [`unsloth/Qwen3-4B-GGUF`](https://huggingface.co/unsloth/Qwen3-4B-GGUF)<br>• `Qwen3-4B-Q4_K_M.gguf` | **2.33 GiB** (~2.50 GB) | Officially recommended by `stable-diffusion.cpp` (`docs/models/flux2.md`). Strong prompt adherence and edit instruction comprehension; runs exclusively during Stage 1 and offloads out of VRAM before denoising begins. |
| **VAE (FLUX.2 32-ch Autoencoder)** | **`FP16`** (`.safetensors`) | [`Comfy-Org/flux2-dev`](https://huggingface.co/Comfy-Org/flux2-dev/tree/main/split_files/vae)<br>• `split_files/vae/flux2-vae.safetensors` | **320.6 MiB** (~336.2 MB) | Must be the **FLUX.2 32-channel VAE** (not FLUX.1's 16-channel `ae.safetensors`). Paired with `--vae-tiling` and optional `--vae-on-cpu` to prevent FP16 NaN black outputs on Turing GPUs. |

> **Switching Quantizations:** Both `scripts/setup_assets.py` and `flux_klein.app` support `--quant Q3_K_S | Q3_K_M | Q4_K_S | Q4_K_M` without code changes so users can benchmark quality vs. VRAM headroom on their own GPU.

### 2.2 Total Disk, RAM & Stage-by-Stage Peak VRAM Budget

- **Total Workspace Disk Footprint:**
  - `Q3_K_S` profile: `1.96 + 2.33 + 0.31` = **~4.60 GiB** weights (+ portable `sd.cpp` binaries and lightweight Python deps ≈ **~5.5 GB total**).
  - `Q4_K_S` profile: `2.41 + 2.33 + 0.31` = **~5.05 GiB** weights (≈ **~6.0 GB total**).
- **System RAM Usage (16 GB+ recommended):**
  - All 3 components cached in RAM + working buffers + Gradio/Python ≈ **7.0–8.5 GB**, leaving comfortable headroom for the OS.
- **Stage-by-Stage Peak VRAM (with `--offload-to-cpu`):**
  1. **Stage 1 — Prompt Encoding (`Qwen3-4B Q4_K_M`):** ~2.33 GiB weights + ~0.5–0.7 GiB context/KV ≈ **~2.9–3.1 GiB**. *(Fallback: `--clip-on-cpu` moves text encoding to CPU for 0 VRAM usage if desktop apps hold >0.9 GB VRAM.)*
  2. **Stage 2 — Reference Encoding (Edit Mode) & 4-Step Diffusion (`FLUX.2-klein-4B`):** Qwen3 offloads to RAM → DiT loads (`1.96 GiB` for `Q3_K_S`, `2.41 GiB` for `Q4_K_S`) + attention/latent buffers (~0.7–1.2 GiB with `--diffusion-fa` at 512–768px) ≈ **~2.7–3.6 GiB**.
  3. **Stage 3 — VAE Decode (`flux2-vae.safetensors` + `--vae-tiling`):** DiT offloads to RAM → VAE loads (~0.32 GiB + tiled buffers ~0.6–0.9 GiB) ≈ **~1.0–1.3 GiB** (or 0 VRAM with `--vae-on-cpu` in `safe_4gb`).

---

## 3. Architecture Decision: Inference Engine Comparison

The DataCamp tutorial uses Hugging Face `diffusers` (`Flux2KleinPipeline`) in `bfloat16` on a high-VRAM cloud GPU (plus the paid Black Forest Labs API for multi-reference editing). Running that stock code directly on a 4 GB consumer GPU fails with CUDA OOM and `bfloat16` incompatibility.

### Trade-Off Summary
We pair a **managed local `leejet/stable-diffusion.cpp` (`sd-server`) backend with a Gradio 6 Python frontend** over pure `diffusers` because `sd.cpp` natively runs GGUF DiT + GGUF Qwen3-4B + FP16 VAE with zero PyTorch allocator overhead, official prebuilt CUDA 12 (`sm_75`+) and Vulkan binaries, and native async edit/progress/cancel APIs.

| Criterion | **Option A: `stable-diffusion.cpp` (`sd-server`) + Gradio 6 (Chosen)** | Option B: `diffusers` (`Flux2KleinPipeline`) + GGUF (Rejected) | Option C: ComfyUI + GGUF (Rejected) |
| :--- | :--- | :--- | :--- |
| **4 GB VRAM Viability** | **High** — pure GGML C++/CUDA/Vulkan, `--offload-to-cpu`, `--vae-tiling`, `--diffusion-fa`, `--clip-on-cpu`, `--vae-on-cpu` | **Low** — PyTorch CUDA allocator overhead (~1–1.5 GB), OOMs in repeated loops (Diffusers #13079) | High |
| **Native GGUF for BOTH DiT + Qwen3-4B** | **Yes** (officially documented in `docs/models/flux2.md`) | Fragile — known `Flux2Transformer2DModel` GGUF shape-mismatch bugs (Diffusers #13001) & Qwen3 GGUF friction | Yes (via custom nodes) |
| **Older GPU (`sm_75`+) & Setup Ease** | **Verified** — official Windows `cuda12` CI compiles `sm_61`–`sm_120`, bundles `cudart` DLLs (no CUDA Toolkit needed) + Vulkan option | Requires multi-GB PyTorch CUDA wheel; `bf16` unsupported on Turing (`fp16` NaN risk) | Yes |
| **FLUX.2 Klein Editing (`ref_images`)** | **Yes** — native single & multi-reference VAE latent conditioning (`docs/guides/edit.md`) | Yes (`pipe(image=[...])`) | Yes |
| **Matches Gradio Studio App Goal** | **100%** — custom Gradio 6 Generate-and-Edit + History Studio in Python | 100% (on high-VRAM GPUs) | No (node-graph UI, not a custom Gradio app) |
| **Python Dependency Footprint** | **Lightweight** — `gradio`, `httpx`, `pillow`, `pydantic`, `huggingface-hub`, `tqdm` | Heavy PyTorch + CUDA wheel footprint | Separate runtime |

---

## 4. System Architecture & Data Flow

```text
┌───────────────────────────────────────────────────────────────────────────┐
│  Browser (http://127.0.0.1:7860)                                          │
│  Gradio 6 UI: Generate · Edit / Multi-Ref · Live Progress · History       │
└───────────────────────────────┬───────────────────────────────────────────┘
                                │ Gradio Events (Python 3.11+ .venv)
┌───────────────────────────────▼───────────────────────────────────────────┐
│  src/flux_klein/                                                          │
│  ├── app.py             (CLI entry point, lifecycle hooks, Gradio launch) │
│  ├── config.py          (Pydantic v2 AppConfig, quant profiles, presets)  │
│  ├── ui.py              (Gradio 6 Blocks layout, StudioController)        │
│  ├── history.py         (HistoryStore PNG/JSON persistence + gallery)     │
│  ├── client.py          (Typed httpx client for sd-server native API)     │
│  └── server_manager.py  (Spawns & monitors local sd-server subprocess)    │
└───────────────────────────────┬───────────────────────────────────────────┘
                                │ HTTP JSON on 127.0.0.1:1234 (localhost only)
                                │ POST /sdcpp/v1/img_gen  (202 Accepted)
                                │ GET  /sdcpp/v1/jobs/{id} (stage/step poll)
                                │ POST /sdcpp/v1/jobs/{id}/cancel
┌───────────────────────────────▼───────────────────────────────────────────┐
│  bin/sd-server  (stable-diffusion.cpp CUDA 12 / Vulkan portable binary)   │
│  Flags: --diffusion-model ... --llm ... --vae ... --offload-to-cpu        │
│         --vae-tiling [--diffusion-fa] [--vae-on-cpu] [--clip-on-cpu]      │
│  Models stay cached in RAM; active stage swaps into GPU VRAM              │
└───────────────────────────────────────────────────────────────────────────┘
```

### Key `sd-server` Native API Contract (`examples/server/api.md`)
- **Health & Status:** `GET /sdcpp/v1/models/status` (fallback `GET /v1/models`).
- **Submit Text-to-Image or Reference Edit:** `POST /sdcpp/v1/img_gen` → `202 Accepted` with `{"id": "job_...", "poll_url": "/sdcpp/v1/jobs/..."}`.
  - **Generate:** `ref_images: []`, `prompt`, `width`, `height`, `seed`, `sample_params: {sample_method: "euler", sample_steps: 4, guidance: {txt_cfg: 1.0}}`, `vae_tiling_params: {enabled: true}`, `output_format: "png"`.
  - **Edit:** Same schema, passing `ref_images: ["data:image/png;base64,..."]` (1–2 reference images encoded into FLUX.2 VAE reference latents with increasing position indexing).
- **Progress Polling:** `GET /sdcpp/v1/jobs/{id}` returns live `progress.stage` (`conditioning`, `vae_encode`, `sampling`, `vae_decode`, `encoding`), `progress.completed / progress.total`, and `result.images[0].b64_json` on `status == "completed"`.
- **Job Cancellation:** `POST /sdcpp/v1/jobs/{id}/cancel` interrupts an active or queued job cleanly without restarting the server.

---

## 5. Project Directory Structure

All runtime assets stay self-contained inside the repository root:

```text
flux_klein/
├── .gitignore                          # Excludes bin/, models/, outputs/, .hf_cache/, .env, .venv/
├── pyproject.toml                      # Project metadata, pinned dependencies, pytest/ruff config
├── README.md                           # Quickstart, presets, and troubleshooting
├── IMPLEMENTATION_PLAN.md              # Architecture and implementation plan
├── bin/                                # Portable sd-server / sd-cli + runtime DLLs (gitignored)
├── models/                             # Downloaded GGUF & VAE weights (gitignored)
│   ├── diffusion_models/
│   │   └── flux-2-klein-4b-Q3_K_S.gguf # (and/or Q3_K_M, Q4_K_S, Q4_K_M)
│   ├── text_encoders/
│   │   └── Qwen3-4B-Q4_K_M.gguf
│   └── vae/
│       └── flux2-vae.safetensors
├── outputs/                            # Saved PNGs + JSON sidecars (gitignored)
├── scripts/
│   ├── setup_assets.py                 # Parallel/resumable downloader + verifier (--print-urls, --check)
│   └── smoke_test.py                   # CLI end-to-end verification (1 generate + 1 edit)
├── src/
│   └── flux_klein/
│       ├── __init__.py
│       ├── config.py                   # Pydantic v2 config, quant profiles, hardware presets, argv builder
│       ├── server_manager.py           # Subprocess lifecycle for sd-server with healthcheck & cleanup
│       ├── client.py                   # Typed httpx client for /sdcpp/v1/*, image codec, NaN check
│       ├── history.py                  # HistoryEntry & HistoryStore atomic disk persistence
│       ├── ui.py                       # Gradio 6 studio UI, StudioController, responsive reference panel
│       └── app.py                      # Main CLI entrypoint (`flux-klein-studio`)
└── tests/
    ├── test_config.py                  # Dimension snapping, seeds, quant paths, preset commands
    ├── test_client.py                  # Mocked respx tests for generate, edit, polling, cancel, errors
    ├── test_history.py                 # Atomic save, load ordering, path-traversal guard, captions
    ├── test_server_manager.py          # Startup checks, readiness fallback, early exit, clean stop
    ├── test_setup_assets.py            # Zip Slip guard, release fallback, Range resume, parallel chunks
    └── test_ui.py                      # Progress mapping, StudioController flows, Gradio 6 warnings check
```

---

## 6. Feature Mapping to the DataCamp Tutorial (Plus Low-VRAM Upgrades)

| DataCamp Tutorial Step | Implementation in This Project |
| :--- | :--- |
| **Step 1: Environment Setup** | Lightweight Python deps (`gradio>=6,<7`, `httpx`, `pillow`, `pydantic`, `huggingface-hub`, `tqdm`) in `.venv`; portable `stable-diffusion.cpp` CUDA 12 / Vulkan binaries in `bin/`. |
| **Step 2: Load FLUX.2 Klein 4B** | Verified GGUF weights (`Q3_K_S` default, optional `Q4_K_S`, `Qwen3-4B-Q4_K_M`, `flux2-vae.safetensors`) in `models/`. `SdServerManager` launches `sd-server` with `--offload-to-cpu --vae-tiling` and preset flags. |
| **Step 3: Helper Functions** | Multiple-of-16 dimension sanitizer (capped at `1024×1024`), PIL ↔ base64 PNG codec, reproducible seed resolver, black-image FP16 NaN detector, and hardware VRAM presets (`safe_4gb`, `balanced_4gb`, `cpu_safe`). |
| **Step 4: Generate & Image Editing** | Unified canvas + prompt workflow:<br>• **Generate** (`ref_images=[]`) runs 4 distilled steps (`cfg=1.0`, `euler`).<br>• **Edit** automatically uses uploaded reference images (1–2) or falls back to the active canvas image for seamless *generate → edit → edit* loops. |
| **Step 5: Session History** | `gr.State` list of `HistoryEntry` records persisted atomically as PNG + JSON sidecars in `outputs/`, rendered in `gr.Gallery` with one-click non-destructive canvas restore. |
| **Step 6: Gradio UI** | **Gradio 6 compliant** (`theme=gr.themes.Soft()` and `css` passed to `demo.launch()`): live **Check Server** latency/status banner, 2 quick examples, responsive reference image dropzones, resolution/advanced settings, single-job concurrency queue + immediate `queue=False` **Cancel**, and live `gr.Progress`. |

---

## 7. Build & Verification Phases

1. **Phase 1 — Scaffold & Dependencies:** Create `.gitignore`, `pyproject.toml`, and `src/flux_klein/` package; install runtime and dev (`pytest`, `respx`, `ruff`) dependencies in `.venv`.
2. **Phase 2 — Asset Downloader (`scripts/setup_assets.py`):** Idempotent, resumable downloader with GitHub API + HTML fallback, parallel HTTP `Range` chunks + `tqdm` progress bar, Zip Slip extraction guard, `--print-urls` for external download managers (XDM/IDM), `--check` verifier, and workspace-local `HF_HOME`.
3. **Phase 3 — Core Backend (`config.py`, `server_manager.py`, `client.py`, `history.py`):** Pydantic v2 models, subprocess lifecycle with rotating log buffer & `atexit` cleanup, typed `/sdcpp/v1/*` client, and atomic PNG/JSON history store.
4. **Phase 4 — Gradio 6 UI & Entrypoint (`ui.py`, `app.py`):** Thread-safe `StudioController`, single-job concurrency protection for 4 GB VRAM, immediate cancellation, responsive reference cards, and localhost-only launch.
5. **Phase 5 — Automated Tests & Hardware Smoke Test:** Full deterministic `pytest` + `respx` unit suite, `ruff` lint/format checks, and `scripts/smoke_test.py` end-to-end generate + reference-edit verification on real GPU hardware.

---

## 8. Risks, Mitigations & Security Hygiene

| Risk / Edge Case | Mitigation |
| :--- | :--- |
| **Older/Turing (`sm_75`) FP16 VAE NaN / solid black output** | Enable `--vae-tiling` and `--vae-on-cpu` by default (`safe_4gb`), plus automatic near-black pixel variance detection with an actionable UI warning. |
| **Flash Attention (`--diffusion-fa`) instability on older GPUs** | Configurable per preset (`cpu_safe` disables `--diffusion-fa` and moves Qwen3-4B & VAE to CPU). |
| **Desktop compositor VRAM pressure during Stage 1 (Qwen3-4B)** | Stage-wise `--offload-to-cpu` plus `--clip-on-cpu` fallback in `cpu_safe`. |
| **Missing Windows VC++ Runtime (`0xC0000135`)** | `setup_assets.py` and `server_manager.py` detect exit code `0xC0000135` and print the Microsoft VC++ Redistributable download link. |
| **CUDA driver/runtime mismatch** | Switch seamlessly to Vulkan via `--backend vulkan` in both `setup_assets.py` and `flux_klein.app`. |
| **Slow single-stream CDN downloads** | Parallel multi-connection HTTP `Range` downloads with resume + `--print-urls` for external download managers (XDM/IDM). |

### Security & Hygiene Checklist
- Both `sd-server` and Gradio bind strictly to **`127.0.0.1`** (`share=False` by default).
- Zero hardcoded tokens or secrets; optional `HF_TOKEN` / `GITHUB_TOKEN` read solely from environment variables.
- Output filenames use UTC timestamps + random UUID suffixes (never derived from prompts), Gradio `allowed_paths` is restricted to `outputs/`, and zip extraction guards against Zip Slip path traversal.
- `.gitignore` excludes `bin/`, `models/`, `outputs/`, `.hf_cache/`, `.venv/`, and `.env`.

---

## 9. References

- **Tutorial Inspiration:** [DataCamp — FLUX.2 Klein Tutorial: Building a Generate-and-Edit Image App with Gradio](https://www.datacamp.com/tutorial/flux-2-klein-tutorial)
- **Base Model (Apache 2.0):** [`black-forest-labs/FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
- **Diffusion GGUF Weights:** [`unsloth/FLUX.2-klein-4B-GGUF`](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF)
- **Text Encoder GGUF Weights:** [`unsloth/Qwen3-4B-GGUF`](https://huggingface.co/unsloth/Qwen3-4B-GGUF)
- **FLUX.2 VAE:** [`Comfy-Org/flux2-dev`](https://huggingface.co/Comfy-Org/flux2-dev/tree/main/split_files/vae)
- **Inference Backend:** [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) (`docs/models/flux2.md`, `docs/guides/edit.md`, `examples/server/api.md`)
- **Gradio 6 Migration Guide:** [`gradio-6-migration-guide.md`](https://github.com/gradio-app/gradio/blob/main/guides/11_other-tutorials/gradio-6-migration-guide.md)
