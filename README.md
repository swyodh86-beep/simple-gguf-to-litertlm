# Simple GGUF → LiteRT-LM (`.litertlm`) Converter

A dead-simple ("simple man style") tool to convert **Gemma 4 E2B `.gguf`** models (including uncensored or custom community fine-tunes) into `.litertlm` files for **Handy AI** and **Google AI Edge Gallery**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swyodh86-beep/simple-gguf-to-litertlm/blob/main/Simple_GGUF_to_LiteRTLM.ipynb)
[![Tests](https://github.com/swyodh86-beep/simple-gguf-to-litertlm/actions/workflows/tests.yml/badge.svg)](https://github.com/swyodh86-beep/simple-gguf-to-litertlm/actions/workflows/tests.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

<!-- TODO: add a screenshot or short GIF of the Windows GUI / Colab flow here. -->

---

## Option 1 (Easiest — Zero PC Setup): Google Colab in Your Browser

Works from **any phone, tablet, Mac, Chromebook, or Windows PC** — Google's cloud computer does all the work and drops the finished `.litertlm` straight into your Google Drive.

1. Click the **Open in Colab** button above (or open `Simple_GGUF_to_LiteRTLM.ipynb` in your Google Drive).
2. Click **Play** on **Step 1** (connects Google Drive and installs the tools once).
3. In **Step 2**, type any Hugging Face Gemma 4 E2B GGUF repo (for example `HauhauCS/Gemma-4-E2B-Uncensored-HauhauCS-Aggressive`) or a `.gguf` file in your Drive, then click **Play**.
4. Click **Play** on **Step 3** — your `.litertlm` file saves automatically into `Google Drive / Handy_AI_Models/`.
5. On your phone, download it from Drive and open **Handy AI → Toolbox → Studio → Import `.litertlm`**.

---

## Option 2: Simple Windows Double-Click App (Offline / Local PC)

Want to convert files directly on your Windows PC with a simple window instead of typing commands?

### One-time setup
1. Install [Python 3.12](https://www.python.org/downloads/) *(check **"Add Python to PATH"** during install)*.
2. Install and open [Docker Desktop](https://www.docker.com/products/docker-desktop/).
3. Click the green **Code → Download ZIP** button on this GitHub page and unzip the folder anywhere on your PC.

### Every time you want to convert a model
1. Double-click **`START_CONVERTER.bat`**.
2. **Drag and drop your `.gguf` onto the converter window.** It reads the model header/filename and auto-fills the quantization, matching `mmproj` vision file, output filename, and cleanup setting. You can also drop the text model and `mmproj` together, click **Find GGUFs** on a Hugging Face repo, or use **Browse...**.
3. Click the big gold **Convert to `.litertlm`** button.

> **First run note:** On your very first conversion on Windows, it builds a cached Docker image (`simple-litert-exporter`) once (~3–5 min). Every conversion after that reuses the cached image immediately — no re-downloading PyTorch every time!

---

## What's Improved Over the Original Script
Built with credit on top of [`Leuconoe/gguf-to-litertlm`](https://github.com/Leuconoe/gguf-to-litertlm) (Apache-2.0):
- **Zero manual metadata hunting:** Auto-downloads Gemma 4 E2B config/tokenizer files from the public `unsloth/gemma-4-E2B-it` repo (no Hugging Face login needed).
- **Both Vision & Text-Only work:** Bundles Gemma 4 vision (`text.gguf` + `mmproj.gguf` with the `OIHW → HW_C` patch fix) **and** text-only `.gguf` files cleanly.
- **No `uv` or CLI commands needed:** Cached Docker container includes both `litert-torch` and `litert-lm-builder`.
- **Automatic disk cleanup:** Removes ~15 GB of temporary safetensors/TFLite files automatically once your `.litertlm` is finished.
- **Works from any folder:** No need to move `.gguf` files into the repo folder first.
- **Drag-and-drop auto-fill:** Drop a `.gguf` (or text model + `mmproj` together) and the GUI detects the model, quantization, vision pairing, and output path automatically.

## Tested Models

Help build this table by opening a **Conversion report** issue after a successful or failed conversion.

| Source model | GGUF quant | Mode | Vision? | Tested in | Result |
|---|---|---|---|---|---|
| _Your model here_ | Q4_K_M | Colab / Windows GUI | Yes / No | Handy AI / AI Edge Gallery | ✅ / ❌ |
| VertexAGI/prism-roleplay-2-mini (Qwen3-4B) | Q8_0 | Colab (`Prism_Qwen3_to_LiteRTLM.ipynb`) | No | AI Edge Gallery | ⏳ header validated 398/398 tensors; device test pending |

## Benchmarks

Device, backend, context length, and thermals matter as much as the model name. See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for the results table and a repeatable measurement method.

## Troubleshooting

- **The model repo is not found:** paste the Hugging Face repo ID in `owner/model-name` form, or use a direct `.gguf` file.
- **Vision does not work:** make sure the matching `mmproj` GGUF is in the same folder as the text model, or select it explicitly when prompted.
- **The first Windows conversion is slow:** the first run builds the cached Docker image. Later conversions reuse it.
- **Disk space disappears during conversion:** temporary safetensors/TFLite files are large. Cleanup is automatic, but keep enough free space for the source model, temporary files, and finished `.litertlm`.
- **A non-Gemma/Qwen3 model fails:** Gemma 4 E2B and Qwen3 tensor layouts are supported. Other architectures need their own tensor maps and metadata handling.

## Roadmap

- [ ] Screenshot/GIF walkthrough
- [ ] Community tested-models table
- [ ] Published on-device benchmarks
- [ ] Release ZIP for the Windows GUI
- [ ] Evaluate additional Gemma 4 sizes / architectures

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Conversion reports — successes included — are especially helpful.

## Notes
- Targets **Gemma 4 E2B** `.gguf` models (35 text layers, 16 vision encoder layers) and **Qwen3** text models via `convert_qwen3_prism.py` / `Prism_Qwen3_to_LiteRTLM.ipynb` (strict tensor repack + litert-torch export; blockwise int4 recommended).
- LiteRT-LM export re-quantizes weights into TFLite dynamic-range INT8/INT4 format (GGUF Q3/Q4/Q8 quantization is unpacked to fp16 first, then quantized for Android CPU/GPU).
