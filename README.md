# 🎨 FLUX.2 Klein 4B Studio

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gradio 6](https://img.shields.io/badge/UI-Gradio%206-FF7C00?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![FLUX.2 Klein 4B](https://img.shields.io/badge/Model-FLUX.2%20Klein%204B%20(Apache%202.0)-00A67E)](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
[![Engine](https://img.shields.io/badge/Backend-stable--diffusion.cpp-5C6BC0)](https://github.com/leejet/stable-diffusion.cpp)
[![VRAM](https://img.shields.io/badge/VRAM-4%20GB%2B%20Ready-76B900?logo=nvidia&logoColor=white)](#-hardware-presets)

A **100% local, zero-API-cost** text-to-image generation and iterative reference-based image editing studio built with **Gradio 6** and **`leejet/stable-diffusion.cpp` (`sd-server`)**. Engineered to run Black Forest Labs' open-weight **FLUX.2 Klein 4B** smoothly on **4 GB+ VRAM consumer GPUs** and **16 GB+ system RAM** using GGUF quantization and stage-wise CPU offloading — no PyTorch bloat, no CUDA Toolkit installation, and no cloud fees.

---

## ✨ Features

- 🖼️ **Unified Generate & Edit Workflow** — Generate fresh images in **4 distilled steps** and iterate seamlessly (*generate → edit → edit again*) directly from the active canvas.
- 🧩 **Single & Multi-Reference Editing** — Upload 1–2 custom reference images (or promote the current output to Reference 1 in one click) for local subject/style/instruction edits without paid APIs.
- ⚡ **Built for 4 GB+ VRAM GPUs** — Runs GGUF-quantized FLUX.2 Klein 4B + Qwen3-4B text encoder + FP16 FLUX.2 VAE via `sd-server` with stage-wise `--offload-to-cpu`, `--vae-tiling`, and Turing-safe FP16 NaN safeguards.
- 📊 **Live Stage Progress & Instant Cancel** — Tracks `conditioning → sampling (step X/4) → vae_decode` in real time, with a queue-bypassing **Cancel** button and live **Check Server** latency diagnostics.
- 🗂️ **Persistent Session History & Rollback** — Auto-saves every PNG + JSON metadata sidecar to `outputs/`; click any gallery thumbnail to restore the image, prompt, and seed back onto the canvas.
- 📦 **Self-Contained & Portable Storage** — Keeps binaries (`bin/`), weights (`models/`), Hugging Face cache (`.hf_cache/`), and generations (`outputs/`) cleanly inside the project folder.

---

## 🏗️ Architecture

```text
┌────────────────────────────────────────┐      HTTP (127.0.0.1:7860)
│  🌐 Browser — Gradio 6 Studio UI       │  <── localhost-only (share=False)
└───────────────────┬────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────┐
│  🐍 flux_klein (Python + Pydantic v2)  │
│  • Single-job VRAM concurrency queue   │
│  • Immediate Cancel (queue=False)      │
│  • HistoryStore (outputs/*.png + json) │
└───────────────────┬────────────────────┘
                    │  HTTP /sdcpp/v1/* (127.0.0.1:1234)
                    ▼
┌────────────────────────────────────────┐
│  ⚙️ bin/sd-server (CUDA 12 / Vulkan)   │
│  • FLUX.2 Klein 4B GGUF (Q3_K_S/Q4_K_S)│
│  • Qwen3-4B-Q4_K_M.gguf text encoder   │
│  • flux2-vae.safetensors (FP16 32-ch)  │
└────────────────────────────────────────┘
```

---

## 📦 Model & Quantization Profiles

All model weights are **public and ungated** (no Hugging Face account required).

| Component | Quant / Format | Artifact Filename | Size | Source |
| :--- | :--- | :--- | :--- | :--- |
| 🎯 **Diffusion (`Q3_K_S`, default)** | 3-bit K-quant | `flux-2-klein-4b-Q3_K_S.gguf` | `1.96 GiB` | [`unsloth/FLUX.2-klein-4B-GGUF`](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF) |
| 🎯 **Diffusion (`Q3_K_M`)** | 3-bit K-quant | `flux-2-klein-4b-Q3_K_M.gguf` | `1.98 GiB` | [`unsloth/FLUX.2-klein-4B-GGUF`](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF) |
| 🎯 **Diffusion (`Q4_K_S`, upgrade)** | 4-bit K-quant | `flux-2-klein-4b-Q4_K_S.gguf` | `2.41 GiB` | [`unsloth/FLUX.2-klein-4B-GGUF`](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF) |
| 🎯 **Diffusion (`Q4_K_M`)** | 4-bit K-quant | `flux-2-klein-4b-Q4_K_M.gguf` | `2.43 GiB` | [`unsloth/FLUX.2-klein-4B-GGUF`](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF) |
| 📝 **Text Encoder (`Qwen3-4B`)** | 4-bit K-quant | `Qwen3-4B-Q4_K_M.gguf` | `2.33 GiB` | [`unsloth/Qwen3-4B-GGUF`](https://huggingface.co/unsloth/Qwen3-4B-GGUF) |
| 🎞️ **VAE (FLUX.2 32-ch)** | FP16 Safetensors | `flux2-vae.safetensors` | `320.6 MiB` | [`Comfy-Org/flux2-dev`](https://huggingface.co/Comfy-Org/flux2-dev/tree/main/split_files/vae) |

---

## 🚀 Quickstart

### 1️⃣ Clone & Install Dependencies

Requires **Python 3.11+** and a GPU with **4 GB+ VRAM** (CUDA 12 or Vulkan) and **16 GB+ system RAM**.

```bash
git clone <your-repo-url>
cd flux_klein
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
# or with uv (faster):
# uv pip install -e ".[dev]"
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2️⃣ Download `sd-server` Binaries & Model Weights

Preview planned downloads without writing any files:
```bash
python scripts/setup_assets.py --quant Q3_K_S --dry-run
```

Download the default **`Q3_K_S`** profile + portable CUDA 12 `sd-server` (~5.0 GB total, using parallel multi-connection downloads with automatic resume):
```bash
python scripts/setup_assets.py --quant Q3_K_S
```

Useful setup options:
```bash
# Use Q4_K_S for higher detail (slightly tighter on 4 GB VRAM)
python scripts/setup_assets.py --quant Q4_K_S

# Use Vulkan instead of CUDA 12 (much smaller binary download, broad GPU support)
python scripts/setup_assets.py --quant Q3_K_S --backend vulkan

# Verify that all binaries, DLLs, and model weights are ready
python scripts/setup_assets.py --quant Q3_K_S --check
```

> 💡 **Prefer an external download manager (XDM / IDM / aria2c)?**
> Print direct download URLs with:
> ```bash
> python scripts/setup_assets.py --quant Q3_K_S --print-urls
> ```
> Extract the downloaded binary archive(s) directly into `bin/` (so `sd-server` and any runtime `.dll` files sit side-by-side), then pull only the models with:
> ```bash
> python scripts/setup_assets.py --quant Q3_K_S --skip-binaries
> ```

### 3️⃣ Run the End-to-End Hardware Smoke Test

Runs 1 text-to-image generation and 1 reference-based edit (`512×512`, 4 steps), saving results to `outputs/smoke_test/`:
```bash
python scripts/smoke_test.py
```

### 4️⃣ Launch the Gradio 6 Studio

```bash
python -m flux_klein.app --open-browser
# or via the installed console script:
flux-klein-studio --open-browser
```

Open **`http://127.0.0.1:7860`** in your browser.

Common launch flags:
```bash
# Use Q4_K_S with GPU VAE decode (balanced_4gb)
python -m flux_klein.app --quant Q4_K_S --preset balanced_4gb --open-browser

# Attach to an already-running sd-server instance
python -m flux_klein.app --no-start-server

# Switch backend or custom localhost ports
python -m flux_klein.app --backend vulkan --server-port 1234 --ui-port 7860
```

---

## ⚙️ Hardware Presets

| Preset | `sd-server` Flags | Recommended For |
| :--- | :--- | :--- |
| 🛡️ **`safe_4gb`** *(default)* | `--offload-to-cpu --vae-tiling --diffusion-fa --vae-on-cpu` | 4 GB VRAM GPUs & Turing (`sm_75`) cards; eliminates FP16 VAE NaN black images |
| ⚡ **`balanced_4gb`** | `--offload-to-cpu --vae-tiling --diffusion-fa` | Faster GPU VAE decode on cards where FP16 VAE runs without overflow |
| 🧊 **`cpu_safe`** | `--offload-to-cpu --vae-tiling --vae-on-cpu --clip-on-cpu` | Maximum stability fallback (disables Flash Attention; runs Qwen3-4B & VAE on CPU) |

---

## 🧪 Development & Testing

```bash
pytest -v
ruff check .
ruff format --check .
```

All unit tests mock the `sd-server` HTTP boundary via `respx` — zero network calls or GPU hardware required to run CI.

---

## 🛠️ Troubleshooting

- ⬛ **Solid black output (FP16 VAE NaN on older/Turing GPUs):** Keep `--preset safe_4gb` (default, decodes VAE on CPU) or switch to `--preset cpu_safe`.
- 💥 **Out of Memory (OOM) at `1024×1024`:** Start at `512×512` or `768×512`, keep VAE tiling enabled, and use `--quant Q3_K_S` with 1–2 reference images.
- 🧩 **Windows exit code `0xC0000135` (missing DLL):** Install the [Microsoft Visual C++ Redistributable (2015–2022 x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe) and verify `cudart64_*.dll` + `cublas64_*.dll` sit directly inside `bin/` next to `sd-server.exe`.
- 📈 **Windows Task Manager shows `0%` GPU during generation:** Task Manager defaults to the **3D** graph, while CUDA compute appears under the **Cuda** graph dropdown — or monitor live with `nvidia-smi -l 1`.
- 🔄 **CUDA runtime or driver issues:** Switch effortlessly to Vulkan:
  ```bash
  python scripts/setup_assets.py --quant Q3_K_S --backend vulkan
  python -m flux_klein.app --backend vulkan
  ```

---

## 📄 Credits & References

- **Model:** [Black Forest Labs — FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (Apache 2.0)
- **GGUF Quantizations:** [Unsloth](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF) & [Comfy-Org](https://huggingface.co/Comfy-Org/flux2-dev)
- **Inference Engine:** [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) (MIT)
- **Architecture Notes:** See [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md) for the full design rationale and memory budget breakdown.
