"""Convert a Qwen3 GGUF (default: Prism Roleplay 2 Mini Q8_0) to .litertlm.

Run on Colab or a PC with enough RAM/disk — not on a small VM.
Pipeline: download GGUF + tokenizer/config -> dequantize -> strict Qwen3
repack to HF layout -> litert-torch export_hf (blockwise int4 or int8)
-> validate with fixed prompts via litert-lm CLI if available.

Versions matter: pin litert-torch / litert-lm and record them; newer
GPU-composite exports need LiteRT-LM 0.19+ on device.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from converter_core import convert_gguf_to_safetensors, repack_qwen3

REPO = "VertexAGI/prism-roleplay-2-mini"
GGUF_FILE = "prism-roleplay-2-mini-Q8_0.gguf"
META_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json",
              "vocab.json", "merges.txt", "special_tokens_map.json",
              "added_tokens.json", "chat_template.jinja", "generation_config.json"]


def download(work: Path) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download
    gguf = Path(hf_hub_download(REPO, GGUF_FILE, local_dir=work / "src"))
    meta = work / "metadata"; meta.mkdir(parents=True, exist_ok=True)
    for name in META_FILES:
        try:
            hf_hub_download(REPO, name, local_dir=meta)
        except Exception as e:
            print(f"skip {name}: {e}")
    return gguf, meta


def export_hf(hf_dir: Path, out_dir: Path, quant: str, kv: int) -> None:
    """litert-torch export. Blockwise int4 (block 32) retains quality on
    small models; channelwise int4 (tool default) collapses them."""
    from litert_torch.generative.export_hf.export import export
    kwargs = dict(model=str(hf_dir), output_dir=str(out_dir),
                  cache_length=kv, trust_remote_code=True,
                  externalize_embedder=True)
    if quant == "int4":
        # Built-in blockwise int4 (block 32) recipe; custom JSON recipes
        # need a quant_config field our placeholder lacked.
        kwargs["quantization_recipe"] = "dynamic_wi4b32_afp32"
    elif quant == "int8":
        kwargs["quantization_recipe"] = "dynamic_int8"
    export(**kwargs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=Path("prism_work"))
    ap.add_argument("--quant", choices=["int4", "int8"], default="int4")
    ap.add_argument("--kv", type=int, default=4096)
    ap.add_argument("--skip-export", action="store_true", help="stop after HF repack")
    args = ap.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    gguf, meta = download(args.work)
    unpacked = args.work / "unpacked"
    convert_gguf_to_safetensors(gguf, unpacked, dtype="fp16",
                                shard_size_gb=2.0, force=True)
    # Prism's config.json carries MLX quantization_config; transformers
    # rejects it on load. Our weights are dequantized fp16, so strip it.
    cfg_path = meta / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        if cfg.pop("quantization_config", None) is not None:
            cfg_path.write_text(json.dumps(cfg, indent=2))
            print("Stripped MLX quantization_config from config.json")
    hf_dir = args.work / "hf"
    result = repack_qwen3(unpacked, meta, hf_dir, layers=36, tied_embeddings=True)
    print(json.dumps(result))
    if args.skip_export:
        print(f"HF model ready at {hf_dir}; export skipped.")
        return
    out = args.work / "litertlm"
    export_hf(hf_dir, out, args.quant, args.kv)
    print(f"Done. Artifacts in {out}")
    print("Validate: litert-lm run --model_path <file>.litertlm --prompt 'Hello, who are you?'")


if __name__ == "__main__":
    main()
