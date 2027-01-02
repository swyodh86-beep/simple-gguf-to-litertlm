"""
Simple GGUF -> LiteRT-LM (.litertlm) Converter Core for Gemma 4 E2B.

Built on top of Leuconoe/gguf-to-litertlm (Apache-2.0) with quality-of-life upgrades:
  - Auto-downloads public Gemma 4 E2B metadata/tokenizer files (zero manual hunting)
  - Supports both Vision (text + mmproj GGUF) and Text-Only GGUF bundling
  - Auto-detects matching mmproj files in the same folder
  - Downloads directly from Hugging Face URLs or repo IDs
  - Uses a cached Docker image on Windows/macOS (no 3 GB re-download per run)
  - Works with files anywhere on disk and optionally cleans up temp work files
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


DEFAULT_METADATA_REPO = "unsloth/gemma-4-E2B-it"
REQUIRED_METADATA_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.jinja",
)
OPTIONAL_METADATA_FILES = (
    "generation_config.json",
)

DOCKER_IMAGE_TAG = "simple-litert-exporter:latest"

# Embedded Gemma 4 LiteRT-LM LLM metadata protobuf (supports text turns, tool calls,
# thought channel, and image tokens for Google AI Edge Gallery / Handy AI / LiteRT-LM).
GEMMA4_METADATA_V2 = (
    "CgUKAwoBAhIFCgMKAQESBQoDCgFqEgUKAwoBMiiAIDJhQl8KChIIPHxpbWFnZT4SChIIPGltYWdlfD4qDDx8dG9vbF9j"
    "YWxsPjIMPHRvb2xfY2FsbHw+UgU8fCJ8PloFPHwifD5iEDx8dG9vbF9yZXNwb25zZT5oAXgQgAEQiAHsCTq9A3t7"
    "IGJvc190b2tlbiB9fXslIGZvciBtZXNzYWdlIGluIG1lc3NhZ2VzICV9PHx0dXJuPnslIGlmIG1lc3NhZ2VbJ3Jv"
    "bGUnXSA9PSAnYXNzaXN0YW50JyAlfW1vZGVseyUgZWxzZSAlfXt7IG1lc3NhZ2VbJ3JvbGUnXSB9fXslIGVuZGlm"
    "ICV9CnslIGlmIG1lc3NhZ2VbJ2NvbnRlbnQnXSBpcyBzdHJpbmcgJX17eyBtZXNzYWdlWydjb250ZW50J10gfX17"
    "JSBlbHNlICV9eyUgZm9yIGl0ZW0gaW4gbWVzc2FnZVsnY29udGVudCddICV9eyUgaWYgaXRlbVsndHlwZSddID09"
    "ICd0ZXh0JyAlfXt7IGl0ZW1bJ3RleHQnXSB9fXslIGVsaWYgaXRlbVsndHlwZSddID09ICdpbWFnZScgJX08fGlt"
    "YWdlfD57JSBlbmRpZiAlfXslIGVuZGZvciAlfXslIGVuZGlmICV9PHR1cm58Pgp7JSBlbmRmb3IgJX17JSBpZiBh"
    "ZGRfZ2VuZXJhdGlvbl9wcm9tcHQgJX08fHR1cm4+bW9kZWwKeyUgZW5kaWYgJX1CKQoHdGhvdWdodBISPHxjaGFu"
    "bmVsPnRob3VnaHQKGgo8Y2hhbm5lbHw+"
)

HF_URL_REPO_RE = re.compile(r"huggingface\.co/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)", re.IGNORECASE)
HF_DIRECT_GGUF_RE = re.compile(
    r"huggingface\.co/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)/(?:resolve|blob)/([^/]+)/([^?#]+\.gguf)",
    re.IGNORECASE,
)
REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


@dataclass
class HfGgufFile:
    repo_id: str
    filename: str
    size_bytes: int
    download_url: str
    is_mmproj: bool


@dataclass
class ConversionConfig:
    input_source: str  # Local .gguf path OR Hugging Face direct .gguf URL
    output_path: Path
    vision_source: str | None = None  # Optional local mmproj .gguf OR HF URL
    metadata_dir: Path | None = None
    work_dir: Path | None = None
    dtype: str = "fp16"
    shard_size_gb: float = 6.0
    export_mode: str = "auto"  # auto | docker | local
    cleanup_work: bool = True
    force: bool = True
    hf_token: str | None = None
    project_root: Path | None = None


class ConversionCancelled(RuntimeError):
    """Raised when the user cancels a conversion mid-flight."""


@dataclass
class ModelInspection:
    """Settings inferred from a local GGUF file for drag-and-drop auto-fill."""

    path: Path
    size_bytes: int
    is_mmproj: bool
    quantization: str | None = None
    architecture: str | None = None
    model_name: str | None = None
    block_count: int | None = None
    context_length: int | None = None
    tensor_count: int | None = None
    matching_mmproj: Path | None = None
    suggested_output: Path | None = None
    compatibility: str = "unknown"  # likely | unknown | unsupported | vision-companion
    message: str = ""

    def summary(self) -> str:
        bits = [self.path.name, format_bytes(self.size_bytes)]
        if self.quantization:
            bits.append(self.quantization)
        if self.architecture:
            bits.append(self.architecture)
        if self.block_count is not None:
            bits.append(f"{self.block_count} layers")
        if self.context_length is not None:
            bits.append(f"{self.context_length:,} context")
        if self.matching_mmproj is not None:
            bits.append(f"vision: {self.matching_mmproj.name}")
        return " · ".join(bits)


def format_bytes(num_bytes: int) -> str:
    if num_bytes < 0:
        return "unknown size"
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.2f} {unit}" if unit in ("GB", "TB") else f"{size:.0f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelled("Conversion cancelled by user.")


def _http_headers(hf_token: str | None = None) -> dict[str, str]:
    headers = {"User-Agent": "SimpleGGUFtoLiteRTLM/1.0"}
    token = (hf_token or os.environ.get("HF_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def normalize_hf_url(url_or_path: str) -> str:
    """Converts Hugging Face /blob/ links to direct /resolve/ download links."""
    s = url_or_path.strip()
    match = HF_DIRECT_GGUF_RE.search(s)
    if match:
        repo_id, branch, file_path = match.group(1), match.group(2), match.group(3)
        return f"https://huggingface.co/{repo_id}/resolve/{branch}/{file_path}?download=true"
    return s


def is_url(value: str) -> bool:
    lower = value.strip().lower()
    return lower.startswith("http://") or lower.startswith("https://")


def parse_hf_repo_id(raw_input: str) -> str | None:
    s = raw_input.strip()
    if not s:
        return None
    m = HF_URL_REPO_RE.search(s)
    if m:
        return m.group(1)
    cleaned = s.strip("/")
    if REPO_ID_RE.match(cleaned):
        return cleaned
    return None


def list_hf_gguf_files(repo_or_url: str, hf_token: str | None = None) -> list[HfGgufFile]:
    """Lists all .gguf files inside a public Hugging Face repository."""
    repo_id = parse_hf_repo_id(repo_or_url)
    if not repo_id:
        raise ValueError(f"Not a valid Hugging Face repo ID or link: {repo_or_url}")

    api_url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    req = urllib.request.Request(api_url, headers=_http_headers(hf_token))
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise RuntimeError(
                f"Repository '{repo_id}' requires a Hugging Face token or license acceptance."
            ) from e
        if e.code == 404:
            raise RuntimeError(f"Could not find Hugging Face repository '{repo_id}'.") from e
        raise RuntimeError(f"Hugging Face API error ({e.code}) for '{repo_id}'.") from e

    results: list[HfGgufFile] = []
    for item in payload.get("siblings", []):
        rfilename = item.get("rfilename", "")
        if not rfilename.lower().endswith(".gguf"):
            continue
        size = int(item.get("size") or -1)
        encoded = "/".join(urllib.parse.quote(part, safe="") for part in rfilename.split("/"))
        url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded}?download=true"
        base = rfilename.rsplit("/", 1)[-1]
        is_mm = "mmproj" in base.lower()
        results.append(
            HfGgufFile(
                repo_id=repo_id,
                filename=base,
                size_bytes=size,
                download_url=url,
                is_mmproj=is_mm,
            )
        )
    results.sort(key=lambda f: (f.is_mmproj, f.size_bytes if f.size_bytes > 0 else 10**18, f.filename))
    return results


def download_file(
    url: str,
    dest: Path,
    *,
    hf_token: str | None = None,
    on_log: Callable[[str], None] = print,
    cancel_event: threading.Event | None = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    normalized = normalize_hf_url(url)
    req = urllib.request.Request(normalized, headers=_http_headers(hf_token))
    on_log(f"Downloading {dest.name}...")
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or -1)
        downloaded = 0
        last_pct = -10
        with tmp_path.open("wb") as out:
            while True:
                _check_cancel(cancel_event)
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_pct + 10 or pct == 100:
                        last_pct = pct
                        on_log(f"  {dest.name}: {pct}% ({format_bytes(downloaded)} / {format_bytes(total)})")
    if dest.exists():
        dest.unlink()
    tmp_path.rename(dest)
    return dest


def ensure_gemma4_metadata(
    metadata_dir: Path,
    *,
    repo_id: str = DEFAULT_METADATA_REPO,
    hf_token: str | None = None,
    on_log: Callable[[str], None] = print,
    cancel_event: threading.Event | None = None,
) -> Path:
    """
    Ensures the tiny Gemma 4 E2B metadata/tokenizer files exist locally.
    Downloads missing files automatically from the public unsloth/gemma-4-E2B-it repo.
    """
    metadata_dir.mkdir(parents=True, exist_ok=True)
    missing = [f for f in REQUIRED_METADATA_FILES if not (metadata_dir / f).is_file()]
    if not missing:
        on_log(f"Using cached Gemma 4 metadata in {metadata_dir}")
        return metadata_dir

    on_log(f"Auto-downloading Gemma 4 tokenizer & config files from {repo_id}...")
    for fname in REQUIRED_METADATA_FILES:
        target = metadata_dir / fname
        if target.is_file():
            continue
        url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}?download=true"
        download_file(url, target, hf_token=hf_token, on_log=on_log, cancel_event=cancel_event)

    for fname in OPTIONAL_METADATA_FILES:
        target = metadata_dir / fname
        if target.is_file():
            continue
        url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}?download=true"
        try:
            download_file(url, target, hf_token=hf_token, on_log=on_log, cancel_event=cancel_event)
        except Exception:
            pass
    return metadata_dir


def find_matching_mmproj(text_gguf: Path) -> Path | None:
    """Looks in the same directory as text_gguf for a matching mmproj*.gguf file."""
    if not text_gguf.exists() or not text_gguf.is_file():
        return None
    candidates = [
        p
        for p in text_gguf.parent.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".gguf"
        and "mmproj" in p.name.lower()
        and p.resolve() != text_gguf.resolve()
    ]
    if not candidates:
        return None
    # Prefer fp16 / f16 / bf16 mmproj if multiple exist
    candidates.sort(key=lambda p: (0 if "f16" in p.name.lower() else 1, p.name.lower()))
    return candidates[0]


def suggest_output_path(input_source: str, with_vision: bool) -> Path:
    """Builds a clean default .litertlm filename next to a local GGUF or in ./output."""
    if is_url(input_source):
        clean_url = input_source.split("?", 1)[0]
        stem = Path(urllib.parse.unquote(clean_url)).stem
        parent = Path.cwd() / "output"
    else:
        p = Path(input_source)
        stem = p.stem
        parent = p.parent if p.parent.exists() else Path.cwd() / "output"
    suffix = "-vision.litertlm" if with_vision else ".litertlm"
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-") or "gemma4-converted"
    return parent / f"{safe_stem}{suffix}"


_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:IQ|Q)\d+(?:_[A-Z0-9]+)*|BF16|F16|F32)(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def infer_quantization(filename: str) -> str | None:
    """Infer a GGUF quantization label such as Q4_K_M from a filename."""
    match = _QUANT_RE.search(filename)
    return match.group(1).upper() if match else None


def parse_drop_paths(data: str) -> list[Path]:
    """Parse Tk drag-and-drop payloads, including brace-quoted Windows paths."""
    paths: list[Path] = []
    rest = data.strip()
    while rest:
        if rest.startswith("{"):
            end = rest.find("}")
            if end == -1:
                break
            paths.append(Path(rest[1:end]))
            rest = rest[end + 1 :].strip()
        else:
            parts = rest.split(maxsplit=1)
            paths.append(Path(parts[0]))
            rest = parts[1].strip() if len(parts) > 1 else ""
    return paths


def _metadata_scalar(fields: dict[str, Any], key: str) -> Any:
    field = fields.get(key)
    if field is None:
        return None
    try:
        return _field_value(field)
    except Exception:
        return None


def inspect_gguf(path: Path) -> ModelInspection:
    """
    Inspect a local GGUF header/filename and infer converter settings.

    This intentionally reads metadata only; model weights are not loaded. If the
    optional gguf reader cannot parse the file, filename-based inference still
    lets the GUI auto-fill the model, mmproj pairing, and output path.
    """
    path = Path(path).expanduser()
    is_mmproj = "mmproj" in path.name.lower()
    inspection = ModelInspection(
        path=path,
        size_bytes=path.stat().st_size if path.is_file() else 0,
        is_mmproj=is_mmproj,
        quantization=infer_quantization(path.name),
    )

    fields: dict[str, Any] = {}
    try:
        from gguf import GGUFReader

        reader = GGUFReader(str(path), "r")
        fields = dict(getattr(reader, "fields", {}) or {})
        tensors = getattr(reader, "tensors", None)
        inspection.tensor_count = len(tensors) if tensors is not None else None
    except Exception:
        fields = {}

    architecture = _metadata_scalar(fields, "general.architecture")
    if isinstance(architecture, bytes):
        architecture = architecture.decode("utf-8", errors="ignore")
    inspection.architecture = str(architecture) if architecture else None

    model_name = _metadata_scalar(fields, "general.name")
    if isinstance(model_name, bytes):
        model_name = model_name.decode("utf-8", errors="ignore")
    inspection.model_name = str(model_name) if model_name else None

    arch = inspection.architecture or ""
    for key in (f"{arch}.block_count", "gemma4.block_count", "gemma.block_count"):
        value = _metadata_scalar(fields, key)
        if isinstance(value, (int, float)):
            inspection.block_count = int(value)
            break
    for key in (f"{arch}.context_length", "gemma4.context_length", "gemma.context_length"):
        value = _metadata_scalar(fields, key)
        if isinstance(value, (int, float)):
            inspection.context_length = int(value)
            break

    if is_mmproj:
        inspection.compatibility = "vision-companion"
        inspection.message = "Vision mmproj detected — pair it with a Gemma 4 E2B text model."
        return inspection

    inspection.matching_mmproj = find_matching_mmproj(path)
    inspection.suggested_output = suggest_output_path(
        str(path), with_vision=inspection.matching_mmproj is not None
    )

    filename_hint = path.name.lower().replace("_", "-")
    looks_like_e2b = "gemma-4-e2b" in filename_hint or "gemma4-e2b" in filename_hint
    arch_hint = (inspection.architecture or "").lower()
    if looks_like_e2b or (inspection.block_count == 35 and "gemma" in arch_hint):
        inspection.compatibility = "likely"
        inspection.message = "Looks like Gemma 4 E2B — settings auto-filled."
    elif arch_hint == "qwen3":
        inspection.compatibility = "likely"
        inspection.message = "Qwen3 architecture — supported by the Qwen3 backend; settings auto-filled."
    elif arch_hint and "gemma" not in arch_hint:
        inspection.compatibility = "unsupported"
        inspection.message = (
            f"Architecture '{inspection.architecture}' is not Gemma 4 E2B; "
            "this converter will probably reject it."
        )
    else:
        inspection.compatibility = "unknown"
        inspection.message = "Settings auto-filled; Gemma 4 E2B compatibility could not be confirmed from the header."
    return inspection


def check_environment(project_root: Path | None = None) -> dict[str, Any]:
    """Checks whether Docker, local litert-torch, and litert-lm-builder are available."""
    docker_bin = shutil.which("docker")
    docker_running = False
    docker_image_cached = False
    if docker_bin:
        try:
            res = subprocess.run(
                [docker_bin, "info"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            docker_running = res.returncode == 0
            if docker_running:
                img = subprocess.run(
                    [docker_bin, "image", "inspect", DOCKER_IMAGE_TAG],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=8,
                )
                docker_image_cached = img.returncode == 0
        except Exception:
            docker_running = False

    has_local_litert_torch = shutil.which("litert-torch") is not None
    has_local_builder = shutil.which("litert-lm-builder") is not None
    has_uv = shutil.which("uv") is not None
    return {
        "docker_installed": docker_bin is not None,
        "docker_running": docker_running,
        "docker_image_cached": docker_image_cached,
        "local_litert_torch": has_local_litert_torch,
        "local_builder": has_local_builder,
        "uv_installed": has_uv,
    }


def _run_streaming(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    on_log: Callable[[str], None] = print,
    cancel_event: threading.Event | None = None,
) -> None:
    on_log("$ " + " ".join(shlex.quote(str(c)) for c in cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            _check_cancel(cancel_event)
            stripped = line.rstrip()
            if stripped:
                on_log(stripped)
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"Command failed with exit code {ret}: {cmd[0]}")
    except ConversionCancelled:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise


def _clean_dir(path: Path, force: bool) -> None:
    if path.exists() and force:
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _field_value(field: Any) -> Any:
    import numpy as np

    if field is None:
        return None
    if hasattr(field, "contents"):
        try:
            return field.contents()
        except Exception:
            pass
    try:
        if len(field.data) == 1:
            data = field.parts[field.data[0]]
            if getattr(data, "shape", ()) == ():
                return data.item()
            if getattr(data, "dtype", None) == np.uint8:
                return bytes(data.tolist()).decode("utf-8")
            return data.tolist()
    except Exception:
        return str(field)
    return str(field)


def _write_sharded_safetensors(
    output_dir: Path,
    tensors_iter,
    metadata: dict[str, str],
    shard_size_gb: float,
    on_log: Callable[[str], None] = print,
    cancel_event: threading.Event | None = None,
) -> None:
    from safetensors.numpy import save_file

    max_shard_size = int(shard_size_gb * 1024**3)
    shard_paths: list[Path] = []
    tensor_to_tmp_shard: dict[str, Path] = {}
    tensor_sizes: dict[str, int] = {}
    pending: dict[str, Any] = {}
    current_size = 0

    def flush() -> None:
        nonlocal pending, current_size
        if not pending:
            return
        shard_path = output_dir / f"tmp-shard-{len(shard_paths) + 1:05d}.safetensors"
        sizes = {name: tensor.nbytes for name, tensor in pending.items()}
        save_file(pending, shard_path, metadata=metadata)
        on_log(f"  Saved {shard_path.name} ({sum(sizes.values()) / (1024 ** 3):.2f} GiB)")
        shard_paths.append(shard_path)
        for name in pending:
            tensor_to_tmp_shard[name] = shard_path
        tensor_sizes.update(sizes)
        pending = {}
        current_size = 0

    for name, tensor in tensors_iter:
        _check_cancel(cancel_event)
        if pending and current_size + tensor.nbytes > max_shard_size:
            flush()
        pending[name] = tensor
        current_size += tensor.nbytes
    flush()

    tmp_to_final: dict[Path, str] = {}
    for i, tmp_path in enumerate(shard_paths, start=1):
        final_name = f"model-{i:05d}-of-{len(shard_paths):05d}.safetensors"
        final_path = output_dir / final_name
        if final_path.exists():
            final_path.unlink()
        tmp_path.rename(final_path)
        tmp_to_final[tmp_path] = final_name

    index = {
        "metadata": {"total_size": sum(tensor_sizes.values())},
        "weight_map": {
            name: tmp_to_final[tmp_path]
            for name, tmp_path in sorted(tensor_to_tmp_shard.items())
        },
    }
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def convert_gguf_to_safetensors(
    gguf_path: Path,
    output_dir: Path,
    dtype: str,
    shard_size_gb: float,
    force: bool,
    on_log: Callable[[str], None] = print,
    cancel_event: threading.Event | None = None,
) -> None:
    import numpy as np
    from gguf import GGUFReader, dequantize

    _clean_dir(output_dir, force)
    reader = GGUFReader(str(gguf_path))
    np_dtype = np.float32 if dtype == "fp32" else np.float16
    arch = str(_field_value(reader.fields.get("general.architecture")))
    name = str(_field_value(reader.fields.get("general.name")))
    on_log(f"Unpacking GGUF: {gguf_path.name} (arch={arch}, tensors={len(reader.tensors)})")

    metadata = {
        "general.architecture": arch,
        "general.name": name,
        "general.file_type": str(_field_value(reader.fields.get("general.file_type"))),
        "description": "Model tensors converted from GGUF.",
    }

    total = len(reader.tensors)

    def tensors():
        for i, tensor in enumerate(reader.tensors):
            _check_cancel(cancel_event)
            weights = dequantize(tensor.data, tensor.tensor_type)
            weights = np.ascontiguousarray(weights.astype(np_dtype, copy=False))
            if i == 0 or (i + 1) % 60 == 0 or i + 1 == total:
                on_log(f"  [{i + 1}/{total}] {tensor.name} ({weights.shape})")
            yield tensor.name, weights

    _write_sharded_safetensors(
        output_dir,
        tensors(),
        metadata,
        shard_size_gb,
        on_log=on_log,
        cancel_event=cancel_event,
    )


def _load_tensor(source_dir: Path, weight_map: dict[str, str], name: str):
    import numpy as np
    from safetensors import safe_open

    with safe_open(source_dir / weight_map[name], framework="numpy") as f:
        return np.ascontiguousarray(f.get_tensor(name))


def _finalize_repack(output_dir: Path, shard_paths: list[Path], tensor_to_shard: dict[str, str]) -> None:
    rename_map: dict[str, str] = {}
    for idx, old_path in enumerate(shard_paths, start=1):
        new_name = f"model-{idx:05d}-of-{len(shard_paths):05d}.safetensors"
        new_path = output_dir / new_name
        if new_path.exists():
            new_path.unlink()
        old_path.rename(new_path)
        rename_map[old_path.name] = new_name

    index = {
        "metadata": {"total_size": sum((output_dir / name).stat().st_size for name in rename_map.values())},
        "weight_map": {name: rename_map[shard] for name, shard in sorted(tensor_to_shard.items())},
    }
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_gemma4_text_tensor_map() -> list[tuple[str, str]]:
    """Returns ordered (gguf_tensor_name, hf_gemma4_tensor_name) mappings for Gemma 4 E2B."""
    pairs: list[tuple[str, str]] = [
        ("token_embd.weight", "model.language_model.embed_tokens.weight"),
        ("output_norm.weight", "model.language_model.norm.weight"),
        ("per_layer_token_embd.weight", "model.language_model.embed_tokens_per_layer.weight"),
        ("per_layer_model_proj.weight", "model.language_model.per_layer_model_projection.weight"),
        ("per_layer_proj_norm.weight", "model.language_model.per_layer_projection_norm.weight"),
    ]
    for layer in range(35):
        src = f"blk.{layer}"
        dst = f"model.language_model.layers.{layer}"
        pairs.append((f"{src}.layer_output_scale.weight", f"{dst}.layer_scalar"))
        pairs.append((f"{src}.attn_q.weight", f"{dst}.self_attn.q_proj.weight"))
        pairs.append((f"{src}.attn_q_norm.weight", f"{dst}.self_attn.q_norm.weight"))
        if layer < 15:
            pairs.append((f"{src}.attn_k.weight", f"{dst}.self_attn.k_proj.weight"))
            pairs.append((f"{src}.attn_v.weight", f"{dst}.self_attn.v_proj.weight"))
            pairs.append((f"{src}.attn_k_norm.weight", f"{dst}.self_attn.k_norm.weight"))
        pairs.extend(
            [
                (f"{src}.attn_output.weight", f"{dst}.self_attn.o_proj.weight"),
                (f"{src}.ffn_gate.weight", f"{dst}.mlp.gate_proj.weight"),
                (f"{src}.ffn_up.weight", f"{dst}.mlp.up_proj.weight"),
                (f"{src}.ffn_down.weight", f"{dst}.mlp.down_proj.weight"),
                (f"{src}.attn_norm.weight", f"{dst}.input_layernorm.weight"),
                (f"{src}.post_attention_norm.weight", f"{dst}.post_attention_layernorm.weight"),
                (f"{src}.ffn_norm.weight", f"{dst}.pre_feedforward_layernorm.weight"),
                (f"{src}.post_ffw_norm.weight", f"{dst}.post_feedforward_layernorm.weight"),
                (f"{src}.inp_gate.weight", f"{dst}.per_layer_input_gate.weight"),
                (f"{src}.proj.weight", f"{dst}.per_layer_projection.weight"),
                (f"{src}.post_norm.weight", f"{dst}.post_per_layer_input_norm.weight"),
            ]
        )
    return pairs


def repack_gemma4_text(
    source_dir: Path,
    metadata_dir: Path,
    output_dir: Path,
    shard_size_gb: float,
    force: bool,
    on_log: Callable[[str], None] = print,
    cancel_event: threading.Event | None = None,
) -> None:
    from safetensors.numpy import save_file

    _clean_dir(output_dir, force)
    source_index = json.loads((source_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    source_weight_map: dict[str, str] = source_index["weight_map"]
    for path in metadata_dir.iterdir():
        if path.is_file():
            shutil.copy2(path, output_dir / path.name)

    pending: dict[str, Any] = {}
    shard_paths: list[Path] = []
    tensor_to_shard: dict[str, str] = {}
    current_size = 0
    max_shard_size = int(shard_size_gb * 1024**3)

    def flush() -> None:
        nonlocal pending, current_size
        if not pending:
            return
        shard_name = f"model-{len(shard_paths) + 1:05d}-of-PENDING.safetensors"
        save_file(pending, output_dir / shard_name, metadata={"format": "pt"})
        shard_paths.append(output_dir / shard_name)
        for name in pending:
            tensor_to_shard[name] = shard_name
        pending = {}
        current_size = 0

    for source_name, target_name in build_gemma4_text_tensor_map():
        _check_cancel(cancel_event)
        if source_name not in source_weight_map:
            continue
        tensor = _load_tensor(source_dir, source_weight_map, source_name)
        pending[target_name] = tensor
        current_size += tensor.nbytes
        if current_size >= max_shard_size:
            flush()

    flush()
    if not tensor_to_shard:
        raise RuntimeError(
            "No Gemma 4 E2B tensors were matched in this GGUF file. "
            "Make sure you selected a Gemma 4 E2B GGUF model."
        )
    _finalize_repack(output_dir, shard_paths, tensor_to_shard)
    on_log(f"Repacked {len(tensor_to_shard)} Gemma 4 text tensors into Hugging Face format.")


def _copy_or_link(source: Path, dest: Path) -> None:
    if dest.exists():
        return
    try:
        os.link(source, dest)
    except OSError:
        shutil.copy2(source, dest)


def repack_gemma4_vision(
    text_hf_dir: Path,
    mmproj_dir: Path,
    output_dir: Path,
    force: bool,
    on_log: Callable[[str], None] = print,
    cancel_event: threading.Event | None = None,
) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    _clean_dir(output_dir, force)
    text_index = json.loads((text_hf_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    mm_index = json.loads((mmproj_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    text_weight_map: dict[str, str] = text_index["weight_map"]
    mm_weight_map: dict[str, str] = mm_index["weight_map"]

    for path in text_hf_dir.iterdir():
        if path.is_file() and not path.name.endswith(".safetensors") and path.name != "model.safetensors.index.json":
            shutil.copy2(path, output_dir / path.name)

    final_weight_map: dict[str, str] = {}
    for shard_name in sorted(set(text_weight_map.values())):
        _copy_or_link(text_hf_dir / shard_name, output_dir / shard_name)
    final_weight_map.update(text_weight_map)

    vision_tensors: dict[str, Any] = {}

    def add(source_name: str, target_name: str) -> None:
        _check_cancel(cancel_event)
        vision_tensors[target_name] = _load_tensor(mmproj_dir, mm_weight_map, source_name)

    add("v.position_embd.weight", "model.vision_tower.patch_embedder.position_embedding_table")
    patch_weight = _load_tensor(mmproj_dir, mm_weight_map, "v.patch_embd.weight")
    if patch_weight.shape != (768, 3, 16, 16):
        raise ValueError(f"Unexpected v.patch_embd.weight shape: {patch_weight.shape} (expected (768, 3, 16, 16))")
    # GGUF stores v.patch_embd.weight as OIHW; Gemma 4 LiteRT flattens image patches as HW_C.
    vision_tensors["model.vision_tower.patch_embedder.input_proj.weight"] = np.ascontiguousarray(
        patch_weight.transpose(0, 2, 3, 1).reshape(768, 768)
    )
    add("mm.input_projection.weight", "model.embed_vision.embedding_projection.weight")

    for layer in range(16):
        src = f"v.blk.{layer}"
        dst = f"model.vision_tower.encoder.layers.{layer}"
        add(f"{src}.attn_q.weight", f"{dst}.self_attn.q_proj.linear.weight")
        add(f"{src}.attn_k.weight", f"{dst}.self_attn.k_proj.linear.weight")
        add(f"{src}.attn_v.weight", f"{dst}.self_attn.v_proj.linear.weight")
        add(f"{src}.attn_out.weight", f"{dst}.self_attn.o_proj.linear.weight")
        add(f"{src}.attn_q_norm.weight", f"{dst}.self_attn.q_norm.weight")
        add(f"{src}.attn_k_norm.weight", f"{dst}.self_attn.k_norm.weight")
        add(f"{src}.ffn_gate.weight", f"{dst}.mlp.gate_proj.linear.weight")
        add(f"{src}.ffn_up.weight", f"{dst}.mlp.up_proj.linear.weight")
        add(f"{src}.ffn_down.weight", f"{dst}.mlp.down_proj.linear.weight")
        add(f"{src}.ln1.weight", f"{dst}.input_layernorm.weight")
        add(f"{src}.attn_post_norm.weight", f"{dst}.post_attention_layernorm.weight")
        add(f"{src}.ln2.weight", f"{dst}.pre_feedforward_layernorm.weight")
        add(f"{src}.ffn_post_norm.weight", f"{dst}.post_feedforward_layernorm.weight")

    vision_shard = "model-vision-00001-of-00001.safetensors"
    save_file(vision_tensors, output_dir / vision_shard, metadata={"format": "pt"})
    for name in vision_tensors:
        final_weight_map[name] = vision_shard

    total_size = sum((output_dir / shard).stat().st_size for shard in set(final_weight_map.values()))
    final_index = {
        "metadata": {"total_size": total_size},
        "weight_map": dict(sorted(final_weight_map.items())),
    }
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps(final_index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    on_log(f"Added {len(vision_tensors)} Gemma 4 vision tensors (with OIHW -> HW_C fix).")


# Qwen3-4B (Prism Roleplay 2 Mini base) geometry, for header validation.
PRISM_CONFIG = {
    "layers": 36,
    "hidden": 2560,
    "vocab": 151936,
    "q_heads": 32,
    "kv_heads": 8,
    "head_dim": 128,
    "intermediate": 9728,
    "tie_word_embeddings": True,
}


def build_qwen3_tensor_map(layers: int, tied_embeddings: bool = True) -> list[tuple[str, str]]:
    """Ordered (gguf_name, hf_name) pairs for a Qwen3 text model."""
    pairs: list[tuple[str, str]] = [
        ("token_embd.weight", "model.embed_tokens.weight"),
        ("output_norm.weight", "model.norm.weight"),
    ]
    if not tied_embeddings:
        pairs.append(("output.weight", "lm_head.weight"))
    for layer in range(layers):
        src = f"blk.{layer}"
        dst = f"model.layers.{layer}"
        pairs.extend(
            [
                (f"{src}.attn_norm.weight", f"{dst}.input_layernorm.weight"),
                (f"{src}.attn_q.weight", f"{dst}.self_attn.q_proj.weight"),
                (f"{src}.attn_k.weight", f"{dst}.self_attn.k_proj.weight"),
                (f"{src}.attn_v.weight", f"{dst}.self_attn.v_proj.weight"),
                (f"{src}.attn_output.weight", f"{dst}.self_attn.o_proj.weight"),
                (f"{src}.attn_q_norm.weight", f"{dst}.self_attn.q_norm.weight"),
                (f"{src}.attn_k_norm.weight", f"{dst}.self_attn.k_norm.weight"),
                (f"{src}.ffn_norm.weight", f"{dst}.post_attention_layernorm.weight"),
                (f"{src}.ffn_gate.weight", f"{dst}.mlp.gate_proj.weight"),
                (f"{src}.ffn_up.weight", f"{dst}.mlp.up_proj.weight"),
                (f"{src}.ffn_down.weight", f"{dst}.mlp.down_proj.weight"),
            ]
        )
    return pairs


def expected_shapes(cfg: dict = PRISM_CONFIG) -> dict[str, tuple[int, ...]]:
    """Expected GGUF tensor shapes. GGUF stores dims reversed vs HF;
    llama.cpp GGUF shapes read as (out_features, in_features) here because
    gguf-py reports numpy shape after dequantize in HF orientation."""
    h, v = cfg["hidden"], cfg["vocab"]
    q = cfg["q_heads"] * cfg["head_dim"]
    kv = cfg["kv_heads"] * cfg["head_dim"]
    inter = cfg["intermediate"]
    shapes: dict[str, tuple[int, ...]] = {
        "token_embd.weight": (v, h),
        "output_norm.weight": (h,),
    }
    if not cfg["tie_word_embeddings"]:
        shapes["output.weight"] = (v, h)
    for layer in range(cfg["layers"]):
        src = f"blk.{layer}"
        shapes.update(
            {
                f"{src}.attn_norm.weight": (h,),
                f"{src}.attn_q.weight": (q, h),
                f"{src}.attn_k.weight": (kv, h),
                f"{src}.attn_v.weight": (kv, h),
                f"{src}.attn_output.weight": (h, q),
                f"{src}.attn_q_norm.weight": (cfg["head_dim"],),
                f"{src}.attn_k_norm.weight": (cfg["head_dim"],),
                f"{src}.ffn_norm.weight": (h,),
                f"{src}.ffn_gate.weight": (inter, h),
                f"{src}.ffn_up.weight": (inter, h),
                f"{src}.ffn_down.weight": (h, inter),
            }
        )
    return shapes


def validate_header(tensor_shapes: dict[str, tuple[int, ...]], cfg: dict = PRISM_CONFIG) -> dict:
    """Compare a GGUF header's tensor names/shapes against expectations.
    Returns matched/missing/unexpected/shape_mismatches — no weights read."""
    expected = expected_shapes(cfg)
    matched, missing, mismatched = [], [], []
    for name, shape in expected.items():
        if name not in tensor_shapes:
            missing.append(name)
        elif tuple(tensor_shapes[name]) != shape:
            mismatched.append((name, tuple(tensor_shapes[name]), shape))
        else:
            matched.append(name)
    unexpected = sorted(set(tensor_shapes) - set(expected))
    return {
        "matched": len(matched),
        "expected": len(expected),
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatches": mismatched,
        "ok": not missing and not mismatched,
    }


def repack_qwen3(
    source_dir: Path,
    metadata_dir: Path,
    output_dir: Path,
    layers: int = 36,
    tied_embeddings: bool = True,
    shard_size_gb: float = 2.0,
    on_log: Callable[[str], None] = print,
) -> dict:
    """Repack dequantized GGUF safetensors (source_dir, GGUF names) into
    HF Qwen3 layout (output_dir), copying tokenizer/config from metadata_dir.
    Strict: every expected tensor must be present, unlike the Gemma path's
    skip-missing behavior — a silent partial repack is a broken model."""
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import save_file

    source_index = json.loads((source_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = source_index["weight_map"]

    pairs = build_qwen3_tensor_map(layers, tied_embeddings)
    missing = [src for src, _ in pairs if src not in weight_map]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} Qwen3 tensors, first: {missing[:5]}")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    for path in metadata_dir.iterdir():
        if path.is_file():
            shutil.copy2(path, output_dir / path.name)

    pending: dict[str, Any] = {}
    shard_paths: list[Path] = []
    tensor_to_shard: dict[str, str] = {}
    current_size = 0
    max_shard = int(shard_size_gb * 1024**3)

    def flush() -> None:
        nonlocal pending, current_size
        if not pending:
            return
        name = f"model-{len(shard_paths) + 1:05d}-of-PENDING.safetensors"
        save_file(pending, output_dir / name, metadata={"format": "pt"})
        shard_paths.append(output_dir / name)
        for key in pending:
            tensor_to_shard[key] = name
        pending, current_size = {}, 0

    for src, dst in pairs:
        with safe_open(source_dir / weight_map[src], framework="numpy") as f:
            tensor = np.ascontiguousarray(f.get_tensor(src))
        pending[dst] = tensor
        current_size += tensor.nbytes
        if current_size >= max_shard:
            flush()
    flush()

    rename: dict[str, str] = {}
    for idx, old in enumerate(shard_paths, start=1):
        new_name = f"model-{idx:05d}-of-{len(shard_paths):05d}.safetensors"
        old.rename(output_dir / new_name)
        rename[old.name] = new_name
    index = {
        "metadata": {"total_size": sum((output_dir / n).stat().st_size for n in rename.values())},
        "weight_map": {k: rename[v] for k, v in sorted(tensor_to_shard.items())},
    }
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    on_log(f"Repacked {len(tensor_to_shard)} Qwen3 tensors into HF layout ({len(shard_paths)} shard(s)).")
    return {"tensors": len(tensor_to_shard), "shards": len(shard_paths)}


def write_gemma4_metadata_pb(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(GEMMA4_METADATA_V2))


def _ensure_docker_image(
    project_root: Path,
    on_log: Callable[[str], None] = print,
    cancel_event: threading.Event | None = None,
) -> None:
    inspect = subprocess.run(
        ["docker", "image", "inspect", DOCKER_IMAGE_TAG],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if inspect.returncode == 0:
        on_log(f"Using cached Docker exporter image ({DOCKER_IMAGE_TAG}).")
        return

    dockerfile = project_root / "Dockerfile.litert"
    if not dockerfile.is_file():
        raise FileNotFoundError(f"Missing Dockerfile.litert at {dockerfile}")

    on_log("First-time setup: building cached Docker image with litert-torch & litert-lm-builder (~3-5 min once)...")
    _run_streaming(
        ["docker", "build", "-f", str(dockerfile), "-t", DOCKER_IMAGE_TAG, str(project_root)],
        cwd=project_root,
        on_log=on_log,
        cancel_event=cancel_event,
    )


def _find_tflite(export_dir: Path, preferred: str, fallback_substring: str) -> Path:
    direct = export_dir / preferred
    if direct.is_file():
        return direct
    for candidate in sorted(export_dir.glob("*.tflite")):
        if fallback_substring in candidate.name.lower():
            return candidate
    raise FileNotFoundError(f"Expected TFLite file '{preferred}' not found in {export_dir}")


def _build_litertlm_args(
    export_dir: Path,
    tokenizer_json: Path,
    metadata_pb: Path,
    output_path: Path,
    with_vision: bool,
    *,
    container_work_dir: Path | None = None,
    container_output_file: str | None = None,
) -> list[str]:
    def map_path(p: Path) -> str:
        if container_work_dir is not None:
            rel = p.resolve().relative_to(container_work_dir.resolve()).as_posix()
            return f"/work/{rel}"
        return str(p)

    model_tfl = _find_tflite(export_dir, "model_quantized.tflite", "model")
    embed_tfl = _find_tflite(export_dir, "embedder_quantized.tflite", "embedder")
    per_layer_tfl = _find_tflite(export_dir, "per_layer_embedder_quantized.tflite", "per_layer")

    source_desc = (
        "GGUF text + mmproj vision converted for Handy AI / Google AI Edge Gallery"
        if with_vision
        else "GGUF text-only converted for Handy AI / Google AI Edge Gallery"
    )
    args = [
        "system_metadata",
        "--str", "Authors", "ODML",
        "--str", "Source", source_desc,
        "--str", "Template", "simple-gemma4-vision-turns-v2",
        "llm_metadata", "--path", map_path(metadata_pb),
        "hf_tokenizer", "--path", map_path(tokenizer_json),
        "tflite_model", "--path", map_path(model_tfl), "--model_type", "prefill_decode",
        "tflite_model", "--path", map_path(embed_tfl), "--model_type", "embedder",
        "tflite_model", "--path", map_path(per_layer_tfl), "--model_type", "per_layer_embedder",
    ]
    if with_vision:
        vis_enc = _find_tflite(export_dir, "vision_encoder_quantized.tflite", "vision_encoder")
        vis_adp = _find_tflite(export_dir, "vision_adapter_quantized.tflite", "vision_adapter")
        args.extend(
            [
                "tflite_model", "--path", map_path(vis_enc), "--model_type", "vision_encoder",
                "tflite_model", "--path", map_path(vis_adp), "--model_type", "vision_adapter",
            ]
        )
    out_str = container_output_file if container_output_file is not None else str(output_path)
    args.extend(["output", "--path", out_str])
    return args


def _resolve_export_mode(requested: str) -> str:
    if requested in ("docker", "local"):
        return requested
    env = check_environment()
    if env["local_litert_torch"]:
        return "local"
    if env["docker_running"]:
        return "docker"
    if env["docker_installed"]:
        raise RuntimeError(
            "Docker Desktop is installed but not running. Please open Docker Desktop and click Convert again."
        )
    raise RuntimeError(
        "Neither local 'litert-torch' nor Docker Desktop was found. "
        "On Windows, install & open Docker Desktop, or use the 1-click Google Colab notebook in your browser!"
    )


def convert_to_litertlm(
    config: ConversionConfig,
    *,
    on_progress: Callable[[int, int, str], None] | None = None,
    on_log: Callable[[str], None] = print,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Runs the complete end-to-end GGUF -> .litertlm conversion pipeline."""
    total_steps = 6

    def step(idx: int, msg: str) -> None:
        on_log(f"\n=== Step {idx}/{total_steps}: {msg} ===")
        if on_progress:
            on_progress(idx, total_steps, msg)

    project_root = (config.project_root or Path(__file__).resolve().parent).resolve()
    work_dir = (config.work_dir or (project_root / "work" / "current_conversion")).resolve()
    metadata_dir = (config.metadata_dir or (project_root / "hf_base_metadata" / "gemma-4-e2b-it")).resolve()
    output_path = config.output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    mode = _resolve_export_mode(config.export_mode)
    on_log(f"Export mode: {mode}")

    # Step 1: Resolve input GGUF(s) + auto-download Gemma 4 metadata
    step(1, "Preparing input model & Gemma 4 metadata")
    _check_cancel(cancel_event)
    if is_url(config.input_source):
        dl_name = Path(urllib.parse.unquote(config.input_source.split("?", 1)[0])).name or "input.gguf"
        input_gguf = work_dir / "00-downloads" / dl_name
        if not input_gguf.is_file():
            download_file(config.input_source, input_gguf, hf_token=config.hf_token, on_log=on_log, cancel_event=cancel_event)
    else:
        input_gguf = Path(config.input_source).expanduser().resolve()
        if not input_gguf.is_file():
            raise FileNotFoundError(f"Input GGUF file not found: {input_gguf}")

    vision_gguf: Path | None = None
    if config.vision_source:
        if is_url(config.vision_source):
            vis_name = Path(urllib.parse.unquote(config.vision_source.split("?", 1)[0])).name or "mmproj.gguf"
            vision_gguf = work_dir / "00-downloads" / vis_name
            if not vision_gguf.is_file():
                download_file(config.vision_source, vision_gguf, hf_token=config.hf_token, on_log=on_log, cancel_event=cancel_event)
        else:
            vision_gguf = Path(config.vision_source).expanduser().resolve()
            if not vision_gguf.is_file():
                raise FileNotFoundError(f"Vision mmproj GGUF not found: {vision_gguf}")

    ensure_gemma4_metadata(
        metadata_dir,
        hf_token=config.hf_token,
        on_log=on_log,
        cancel_event=cancel_event,
    )

    text_safe = work_dir / "01-text-safetensors"
    hf_text = work_dir / "02-hf-text"
    mmproj_safe = work_dir / "03-mmproj-safetensors"
    hf_vision = work_dir / "04-hf-vision"
    export_dir = work_dir / "05-litert-export"
    metadata_pb = work_dir / "gemma4_metadata_v2.pb"
    write_gemma4_metadata_pb(metadata_pb)

    # Step 2: Unpack text GGUF -> safetensors
    step(2, "Unpacking GGUF text weights to safetensors")
    convert_gguf_to_safetensors(
        input_gguf, text_safe, config.dtype, config.shard_size_gb, config.force, on_log=on_log, cancel_event=cancel_event
    )

    # Step 3: Repack into Hugging Face Gemma 4 tensor layout
    step(3, "Repacking tensors into Gemma 4 Hugging Face layout")
    repack_gemma4_text(
        text_safe, metadata_dir, hf_text, config.shard_size_gb, config.force, on_log=on_log, cancel_event=cancel_event
    )

    # Free intermediate raw safetensors immediately to save ~5-10 GB disk space
    if config.cleanup_work and text_safe.exists():
        shutil.rmtree(text_safe, ignore_errors=True)

    with_vision = vision_gguf is not None
    hf_for_export = hf_text

    # Step 4: Optional Vision mmproj repack
    if with_vision and vision_gguf is not None:
        step(4, "Adding Gemma 4 mmproj vision encoder")
        convert_gguf_to_safetensors(
            vision_gguf, mmproj_safe, config.dtype, config.shard_size_gb, config.force, on_log=on_log, cancel_event=cancel_event
        )
        repack_gemma4_vision(
            hf_text, mmproj_safe, hf_vision, config.force, on_log=on_log, cancel_event=cancel_event
        )
        if config.cleanup_work and mmproj_safe.exists():
            shutil.rmtree(mmproj_safe, ignore_errors=True)
        hf_for_export = hf_vision
    else:
        step(4, "Skipping vision encoder (text-only mode)")

    # Step 5: Export TFLite via litert-torch
    step(5, "Exporting quantized TFLite models (this is the longest step)")
    _clean_dir(export_dir, config.force)
    task = "image_text_to_text" if with_vision else "text_generation"

    if mode == "local":
        export_cmd = [
            "litert-torch", "export_hf",
            str(hf_for_export), str(export_dir),
            f"--task={task}",
            "--externalize_embedder=True",
            "--bundle_litert_lm=False",
            "--keep_temporary_files=True",
        ]
        if with_vision:
            export_cmd.append("--export_vision_encoder=True")
        _run_streaming(export_cmd, on_log=on_log, cancel_event=cancel_event)

        # Step 6: Bundle into .litertlm locally
        step(6, f"Bundling final {output_path.name}")
        builder_prefix = ["litert-lm-builder"] if shutil.which("litert-lm-builder") else ["uv", "tool", "run", "litert-lm-builder"]
        bundle_args = _build_litertlm_args(
            export_dir,
            hf_for_export / "tokenizer.json",
            metadata_pb,
            output_path,
            with_vision,
        )
        _run_streaming(builder_prefix + bundle_args, on_log=on_log, cancel_event=cancel_event)
    else:
        _ensure_docker_image(project_root, on_log=on_log, cancel_event=cancel_event)
        rel_hf = hf_for_export.resolve().relative_to(work_dir).as_posix()
        rel_exp = export_dir.resolve().relative_to(work_dir).as_posix()
        export_cmd = [
            "docker", "run", "--rm",
            "-v", f"{work_dir}:/work",
            "-w", "/work",
            DOCKER_IMAGE_TAG,
            "litert-torch", "export_hf",
            f"/work/{rel_hf}", f"/work/{rel_exp}",
            f"--task={task}",
            "--externalize_embedder=True",
            "--bundle_litert_lm=False",
            "--keep_temporary_files=True",
        ]
        if with_vision:
            export_cmd.append("--export_vision_encoder=True")
        _run_streaming(export_cmd, on_log=on_log, cancel_event=cancel_event)

        # Step 6: Bundle into .litertlm inside the SAME cached Docker image (zero uv needed!)
        step(6, f"Bundling final {output_path.name}")
        bundle_args = _build_litertlm_args(
            export_dir,
            hf_for_export / "tokenizer.json",
            metadata_pb,
            output_path,
            with_vision,
            container_work_dir=work_dir,
            container_output_file=f"/out/{output_path.name}",
        )
        bundle_cmd = [
            "docker", "run", "--rm",
            "-v", f"{work_dir}:/work",
            "-v", f"{output_path.parent}:/out",
            "-w", "/work",
            DOCKER_IMAGE_TAG,
            "litert-lm-builder",
            *bundle_args,
        ]
        _run_streaming(bundle_cmd, on_log=on_log, cancel_event=cancel_event)

    if config.cleanup_work:
        on_log("Cleaning up temporary intermediate files to save disk space...")
        shutil.rmtree(work_dir, ignore_errors=True)

    size_str = format_bytes(output_path.stat().st_size) if output_path.is_file() else "unknown"
    on_log(f"\nALL DONE! Saved {output_path} ({size_str})")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simple Gemma 4 E2B GGUF -> LiteRT-LM (.litertlm) converter."
    )
    parser.add_argument("--input", required=True, help="Local .gguf path OR direct Hugging Face .gguf URL.")
    parser.add_argument("--vision-encoder", default=None, help="Optional local mmproj .gguf path OR HF URL.")
    parser.add_argument("--output", type=Path, default=None, help="Output .litertlm path (auto-named if omitted).")
    parser.add_argument("--metadata-dir", type=Path, default=None, help="Optional Gemma 4 metadata cache dir.")
    parser.add_argument("--work-dir", type=Path, default=None, help="Optional temporary work directory.")
    parser.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--export-mode", choices=("auto", "docker", "local"), default="auto")
    parser.add_argument("--keep-temp", action="store_true", help="Keep intermediate safetensors/tflite files.")
    parser.add_argument("--hf-token", default=None, help="Optional Hugging Face token for gated repos.")
    args = parser.parse_args()

    vision = args.vision_encoder
    if vision is None and not is_url(args.input):
        auto_mm = find_matching_mmproj(Path(args.input))
        if auto_mm is not None:
            print(f"Auto-detected matching vision encoder: {auto_mm.name}")
            vision = str(auto_mm)

    output = args.output or suggest_output_path(args.input, with_vision=vision is not None)
    cfg = ConversionConfig(
        input_source=args.input,
        output_path=output,
        vision_source=vision,
        metadata_dir=args.metadata_dir,
        work_dir=args.work_dir,
        dtype=args.dtype,
        export_mode=args.export_mode,
        cleanup_work=not args.keep_temp,
        hf_token=args.hf_token,
    )
    convert_to_litertlm(cfg)


if __name__ == "__main__":
    main()
