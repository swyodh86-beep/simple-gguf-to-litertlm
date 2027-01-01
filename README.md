# Simple GGUF → LiteRT-LM (`.litertlm`) Converter

A dead-simple ("simple man style") tool to convert **Gemma 4 E2B `.gguf`** models (including uncensored or custom community fine-tunes) into `.litertlm` files for **Handy AI** and **Google AI Edge Gallery**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swyodh86-beep/simple-gguf-to-litertlm/blob/main/Simple_GGUF_to_LiteRTLM.ipynb)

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
2. Either click **Find GGUFs** on a Hugging Face repo **or** click **Browse...** to pick a `.gguf` on your PC (if a matching `mmproj` vision file is in the same folder, it pairs automatically!).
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

## Notes
- Currently targets **Gemma 4 E2B** `.gguf` models (35 text layers, 16 vision encoder layers).
- LiteRT-LM export re-quantizes weights into TFLite dynamic-range INT8/INT4 format (GGUF Q3/Q4/Q8 quantization is unpacked to fp16 first, then quantized for Android CPU/GPU).
