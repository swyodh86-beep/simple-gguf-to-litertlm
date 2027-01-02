"""Unit tests for converter_core.py and Simple_GGUF_to_LiteRTLM.ipynb."""

import json
import tempfile
import unittest
from pathlib import Path

from converter_core import (
    GEMMA4_METADATA_V2,
    _build_litertlm_args,
    build_gemma4_text_tensor_map,
    build_qwen3_tensor_map,
    expected_shapes,
    validate_header,
    find_matching_mmproj,
    format_bytes,
    infer_quantization,
    inspect_gguf,
    normalize_hf_url,
    parse_drop_paths,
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

    def test_drag_drop_inspection_autofills_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "gemma-4-E2B-it-Q4_K_M.gguf"
            mmproj = root / "mmproj-gemma-4-E2B-f16.gguf"
            model.write_bytes(b"not a real gguf header")
            mmproj.write_bytes(b"vision")

            info = inspect_gguf(model)
            self.assertEqual(info.quantization, "Q4_K_M")
            self.assertEqual(info.compatibility, "likely")
            self.assertEqual(info.matching_mmproj, mmproj)
            self.assertEqual(info.suggested_output.name, "gemma-4-E2B-it-Q4_K_M-vision.litertlm")

            vision_info = inspect_gguf(mmproj)
            self.assertTrue(vision_info.is_mmproj)
            self.assertEqual(vision_info.compatibility, "vision-companion")

    def test_parse_drop_paths_handles_braced_windows_paths(self) -> None:
        paths = parse_drop_paths(r"{C:\My Models\gemma 4.gguf} {C:\My Models\mmproj-f16.gguf}")
        self.assertTrue(str(paths[0]).endswith(r"gemma 4.gguf"))
        self.assertTrue(str(paths[1]).endswith(r"mmproj-f16.gguf"))
        self.assertEqual(infer_quantization("model-IQ4_XS.gguf"), "IQ4_XS")

    def test_colab_notebook_is_valid_json(self) -> None:
        nb_path = Path(__file__).resolve().parent / "Simple_GGUF_to_LiteRTLM.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 4)
        self.assertTrue(len(GEMMA4_METADATA_V2) > 100)
        self.assertEqual(format_bytes(2 * 1024**3), "2.00 GB")


    def test_qwen3_tensor_map_and_header_validation(self) -> None:
        pairs = build_qwen3_tensor_map(36, tied_embeddings=True)
        self.assertEqual(len(pairs), 398)
        self.assertEqual(len({a for a, _ in pairs}), 398)
        self.assertEqual(len({b for _, b in pairs}), 398)
        report = validate_header(expected_shapes())
        self.assertTrue(report["ok"])
        self.assertEqual(report["matched"], 398)
        bad = dict(expected_shapes())
        del bad["blk.7.attn_k.weight"]
        self.assertFalse(validate_header(bad)["ok"])


if __name__ == "__main__":
    unittest.main()
