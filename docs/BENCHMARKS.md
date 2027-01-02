# Benchmarks

Benchmarks are only useful when the device, model, prompt, and runtime settings are recorded with the result. Use this page to collect comparable numbers for converted `.litertlm` models.

## Results

| Date | Device / SoC | App + version | Model | Source GGUF quant | Vision? | Backend | Context | Time to first token | Decode tok/s | Peak RAM | Notes |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---|
| YYYY-MM-DD |  |  | Gemma 4 E2B | Q4_K_M | No | GPU |  |  |  |  |  |

## Suggested method

1. Restart the app and let the phone cool down before starting.
2. Use the same prompt for every run. A short factual prompt measures responsiveness; a longer generation prompt measures sustained decode speed.
3. Record:
   - time to first token,
   - total generated tokens and elapsed generation time,
   - backend (CPU, GPU, or NPU),
   - context length,
   - whether vision/mmproj was bundled,
   - battery level and whether the phone was charging.
4. Run each configuration at least three times and report the median.
5. Note obvious thermal throttling instead of silently averaging a hot run into the result.

Decode speed is:

```text
generated tokens / generation seconds
```

If the app does not expose a token count, say so and report characters or words per second instead of estimating tokens.
