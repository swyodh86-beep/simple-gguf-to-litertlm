"""Unit tests for converter_core.py and Simple_GGUF_to_LiteRTLM.ipynb."""

import json
import tempfile
import unittest
from pathlib import Path

from converter_core import (
    GEMMA4_METADATA_V2,
    _build_litertlm_args,
    build_gemma4_text_tensor_map,
    find_matching_mmproj,
    format_bytes,
    normalize_hf_url,
    parse_hf_repo_id,
    suggest_output_path,
    write_gemma4_metadata_pb,
)


class ConverterCoreTests(unittest.TestCase):
    def test_parse_hf_repo_id_handles_urls_and_ids(self) -> None:
        self.assertEqual(
            parse_hf_repo_id("HauhauCS/Gemma-4-E2B-Uncensored-HauhauCS-Aggressive"),
            "HauhauCS/Gemma-4-E2B-Uncensored-HauhauCS-Aggressive",
        )
        self.assertEqual(
            parse_hf_repo_id("https://huggingface.co/unsloth/gemma-4-E2B-it/tree/main"),
            "unsloth/gemma-4-E2B-it",
        )
        self.assertIsNone(parse_hf_repo_id("not a repo"))

    def test_normalize_hf_url_converts_blob_to_resolve(self) -> None:
        blob = "https://huggingface.co/owner/repo/blob/main/model-Q4_K_M.gguf"
        self.assertEqual(
            normalize_hf_url(blob),
            "https://huggingface.co/owner/repo/resolve/main/model-Q4_K_M.gguf?download=true",
        )

    def test_find_matching_mmproj_prefers_f16(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text_file = root / "gemma-4-e2b-Q4_K_M.gguf"
            mm_q8 = root / "mmproj-gemma-4-e2b-q8_0.gguf"
            mm_f16 = root / "mmproj-gemma-4-e2b-f16.gguf"
            text_file.write_bytes(b"a")
            mm_q8.write_bytes(b"b")
            mm_f16.write_bytes(b"c")
            self.assertEqual(find_matching_mmproj(text_file), mm_f16)

    def test_suggest_output_path_names_vision_and_text(self) -> None:
        out_vis = suggest_output_path("https://huggingface.co/a/b/resolve/main/my-model.gguf?download=true", True)
        out_txt = suggest_output_path("https://huggingface.co/a/b/resolve/main/my-model.gguf?download=true", False)
        self.assertEqual(out_vis.name, "my-model-vision.litertlm")
        self.assertEqual(out_txt.name, "my-model.litertlm")

    def test_gemma4_text_tensor_map_covers_35_layers(self) -> None:
        pairs = build_gemma4_text_tensor_map()
        names = dict(pairs)
        self.assertEqual(names["token_embd.weight"], "model.language_model.embed_tokens.weight")
        self.assertIn("blk.0.attn_k.weight", names)
        self.assertIn("blk.14.attn_k.weight", names)
        self.assertNotIn("blk.15.attn_k.weight", names)  # KV shared on layers 15..34
        self.assertIn("blk.34.attn_q.weight", names)

    def test_build_litertlm_args_text_only_and_vision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            exp = work / "05-litert-export"
            exp.mkdir()
            for fname in (
                "model_quantized.tflite",
                "embedder_quantized.tflite",
                "per_layer_embedder_quantized.tflite",
                "vision_encoder_quantized.tflite",
                "vision_adapter_quantized.tflite",
            ):
                (exp / fname).write_bytes(b"tfl")
            tok = work / "tokenizer.json"
            tok.write_text("{}", encoding="utf-8")
            pb = work / "meta.pb"
            write_gemma4_metadata_pb(pb)
            self.assertGreater(pb.stat().st_size, 100)

            out_file = work / "out.litertlm"
            txt_args = _build_litertlm_args(exp, tok, pb, out_file, with_vision=False)
            self.assertIn("prefill_decode", txt_args)
            self.assertNotIn("vision_encoder", txt_args)

            vis_args = _build_litertlm_args(
                exp, tok, pb, out_file, with_vision=True, container_work_dir=work, container_output_file="/out/out.litertlm"
            )
            self.assertIn("vision_encoder", vis_args)
            self.assertIn("/work/05-litert-export/vision_encoder_quantized.tflite", vis_args)
            self.assertIn("/out/out.litertlm", vis_args)

    def test_colab_notebook_is_valid_json(self) -> None:
        nb_path = Path(__file__).resolve().parent / "Simple_GGUF_to_LiteRTLM.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 4)
        self.assertTrue(len(GEMMA4_METADATA_V2) > 100)
        self.assertEqual(format_bytes(2 * 1024**3), "2.00 GB")


if __name__ == "__main__":
    unittest.main()
