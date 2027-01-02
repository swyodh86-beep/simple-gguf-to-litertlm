# Contributing

Thanks for helping make GGUF → LiteRT-LM conversion simpler.

## Before opening a pull request

1. Keep the “simple-man” rule in mind: a first-time user should not need to hunt for metadata files or memorize CLI flags.
2. Run the unit tests:

   ```bash
   python -m pip install -r requirements.txt
   python -m unittest -v test_converter_core.py
   ```

3. If you change conversion behavior, say which Gemma 4 E2B model and quantization you tested with.
4. If you change the Colab notebook, keep it to the same three-step flow unless there is a strong reason not to.
5. Do not commit model weights or generated artifacts (`.gguf`, `.safetensors`, `.tflite`, `.litertlm`).

## Reporting a conversion

Use the **Conversion report** issue template for both successes and failures. Successful reports help build the tested-models table in the README; failures are much easier to debug with the exact model, quantization, conversion mode, and final log lines.

## Scope

The converter currently targets **Gemma 4 E2B**. Support for another architecture should include:

- tensor-map coverage in tests,
- metadata/tokenizer handling,
- at least one documented end-to-end conversion,
- clear README notes about any limitations.
