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
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from converter_core import convert_gguf_to_safetensors, repack_qwen3

REPO = "VertexAGI/prism-roleplay-2-mini"
GGUF_FILE = "prism-roleplay-2-mini-Q8_0.gguf"
META_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json",
              "vocab.json", "merges.txt", "special_tokens_map.json",
              "added_tokens.json", "chat_template.jinja", "generation_config.json"]


class Heartbeat:
    """Print 'still working' every 30s so long quiet stages never look hung."""
    def __init__(self, stage: str):
        self.stage = stage
        self.start = time.time()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
    def _run(self):
        while not self.stop.wait(30):
            print(f"[heartbeat] still working: {self.stage} "
                  f"({(time.time()-self.start)/60:.1f} min in)", flush=True)
    def __enter__(self):
        print(f"[stage] {self.stage}", flush=True)
        self.thread.start()
        return self
    def __exit__(self, *exc):
        self.stop.set()
        print(f"[stage done] {self.stage} "
              f"({(time.time()-self.start)/60:.1f} min)", flush=True)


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
                  externalize_embedder=True, prefill_lengths=[128],
                  experimental_lightweight_conversion=True, use_v2=False)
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
    ap.add_argument("--export-only", action="store_true",
                    help="reuse existing prism_work/hf, skip download/unpack/repack")
    args = ap.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    hf_dir = args.work / "hf"
    out = args.work / "litertlm"
    if args.export_only:
        if not (hf_dir / "config.json").exists():
            raise SystemExit(f"--export-only but no HF model at {hf_dir}")
        if out.exists():
            for tmp in out.glob("tmp*"):
                shutil.rmtree(tmp, ignore_errors=True)
        print(f"[resume] reusing {hf_dir}, export only", flush=True)
        with Heartbeat("litert-torch export (resume)"):
            export_hf(hf_dir, out, args.quant, args.kv)
        print(f"Done. Artifacts in {out}")
        return
    # Clear stale export temp dirs from earlier runs; they eat disk/RAM.
    if out.exists():
        for tmp in out.glob("tmp*"):
            shutil.rmtree(tmp, ignore_errors=True)
    with Heartbeat("download GGUF + metadata"):
        gguf, meta = download(args.work)
    unpacked = args.work / "unpacked"
    with Heartbeat("dequantize GGUF to safetensors"):
        convert_gguf_to_safetensors(gguf, unpacked, dtype="fp16",
                                    shard_size_gb=0.5, force=True)
    # Prism's config.json carries MLX quantization_config; transformers
    # rejects it on load. Our weights are dequantized fp16, so strip it.
    cfg_path = meta / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        if cfg.pop("quantization_config", None) is not None:
            cfg_path.write_text(json.dumps(cfg, indent=2))
            print("Stripped MLX quantization_config from config.json")
    with Heartbeat("repack to HF Qwen3 layout"):
        result = repack_qwen3(unpacked, meta, hf_dir, layers=36, tied_embeddings=True)
    print(json.dumps(result))
    if args.skip_export:
        print(f"HF model ready at {hf_dir}; export skipped.")
        return
    # Export in a fresh subprocess: dequantize/repack leaves fragmented
    # allocator memory that OOM-kills the export at the Run LiteRT stage.
    print("[stage] export in fresh subprocess (RAM reclaim)", flush=True)
    r = subprocess.run([sys.executable, __file__, "--work", str(args.work),
                        "--quant", args.quant, "--kv", str(args.kv),
                        "--export-only"])
    if r.returncode:
        raise SystemExit(f"export subprocess failed ({r.returncode})")
    print(f"Done. Artifacts in {out}")
    print("Validate: litert-lm run --model_path <file>.litertlm --prompt 'Hello, who are you?'")


if __name__ == "__main__":
    main()
