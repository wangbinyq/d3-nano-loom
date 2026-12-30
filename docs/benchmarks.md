# Decision 3.0 base measurements on gfx1151

Six alternating pairs of fresh processes ran 19 synthetic requests each. With 114 warm requests per backend, median latency was **57.53 ms on Loom and 68.36 ms on llama.cpp**. Long inputs raised Loom's P95 to 525.99 ms. The complete serial mix ran at **0.770×** llama.cpp's throughput. A 100× improvement remains a research target.

[Machine-readable results](results.json) include per-case timings, first-round answers, variation, aggregate errors and boundary checks. [Inputs](../bench/cases.py) are generated locally. The model, dependencies and references are pinned in [sources.json](sources.json) and [requirements.txt](../requirements.txt). Measurements were made from a clean checkout of [41586ba](https://github.com/wangbinyq/d3-nano-loom/commit/41586baba95290f90f07b22f76c300b5674fb934). The release adds documentation and measurements to that code.

## Matched inputs and outputs

There are 13 text or JSON requests and six image requests per round, spanning 23 different questions. Cases cover English, Chinese, free text, null, arrays, nested objects, custom criteria, all three question types, multi-question bundles, one or two images and varied lengths. Repeats give 138 question comparisons including 42 with images. These counts measure agreement on a small regression set. They cannot establish accuracy on real traffic.

| Warm set | Questions with same top option | Option probabilities | Mean absolute difference | Largest absolute difference |
| --- | ---: | ---: | ---: | ---: |
| Text and JSON | 96/96 | 450 | 0.001158 | 0.021342 |
| With images | 42/42 | 102 | 0.000122 | 0.000488 |
| All | 138/138 | 552 | 0.000966 | 0.021342 |

- The comparison checks the question IDs, answer types, option order, score legends, probability mass, choice argmax, expected score and usage. For `noul` it reconstructs the pair (1−p, p). For `score` the top option is the mode. The reported scalar is the expected zero-based level.
- The 18 scalar scores differed by 0.015660 on average and 0.038993 at most in absolute value. The largest gap was on `object2` urgency, 1.090186 against 1.051193 on a 0–2 scale. This case also had the largest probability gap. For any fixed case and option the largest span over six runs was 0 on Loom and 0.009790 on llama.cpp. A close decision can change with numerical rounding.
- Every matched request had identical token usage, totaling 38,580 input tokens per backend and zero generated tokens. A separate check matched all 23 host-rendered prompts between the pinned HF tokenizer and llama.cpp's GGUF `/tokenize`, using pad IDs for image slots. That check does not inspect the server's internal embeddings or every intermediate ID.
- Both processes received identical UTF-8 JSON and the same two GGUFs. No prompt was cropped or requantized. Text matrix products unpack the Q8_0 blocks for FP16 WMMA with scaled FP16 activations and FP32 accumulation. Recurrence, text attention and code projection use FP32. Host softmax uses FP64. The vision checkpoint stays F16. The implementations have different arithmetic and reduction order.

### Changing only the pixels

The first three requests share state, instructions and options. The last two place the same red circle on opposite sides of a white image. The table shows the first paired run.

| Input | Probability compared | Loom | llama.cpp |
| --- | --- | ---: | ---: |
| No picture | red | 0.226876 | 0.218957 |
| Red picture | red | 0.998307 | 0.998183 |
| Blue picture | blue | 0.998009 | 0.998051 |
| Circle on left | left | 0.997209 | 0.997612 |
| Circle on right | right | 0.999413 | 0.999424 |

Both backends chose blue when asked about the second of two pictures, red followed by blue. A blue picture also produced 蓝色 and a high `noul` probability for blue in the same request. All timed images were lossless 256×256 or 384×256 RGB PNGs already on a 32-pixel grid within the GGUF area limits. This avoids decoder and resampler differences. A separate 301×267 image required resizing and produced 165 total tokens on both, with an absolute probability difference of 0.000082. Pillow bicubic resizing, rounding at half steps, color conversion and lossy decoding can differ from mtmd. JPEG and WebP were tested in the Loom service only. General visual understanding and pixel parity for arbitrary input formats remain unmeasured.

## Warm HTTP requests

Times in ms, rates in requests/s and input tokens/s. Each count is per backend. Short single-question text is a subset of text and JSON.

| Set | Count | Backend | P50 | P95 | Requests/s | Tokens/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| All | 114 | Loom | 57.53 | 525.99 | 8.72 | 2,952 |
| All | 114 | llama.cpp | 68.36 | 293.03 | 11.33 | 3,834 |
| Text and JSON | 78 | Loom | 26.53 | 973.09 | 7.55 | 3,014 |
| Text and JSON | 78 | llama.cpp | 35.94 | 414.51 | 11.19 | 4,470 |
| Short single, 91–115 tokens | 42 | Loom | 25.48 | 26.61 | 39.11 | 3,984 |
| Short single, 91–115 tokens | 42 | llama.cpp | 30.25 | 35.95 | 32.39 | 3,299 |
| With images | 36 | Loom | 67.31 | 113.30 | 13.17 | 2,717 |
| With images | 36 | llama.cpp | 78.05 | 122.92 | 11.63 | 2,400 |

The median latency ratio (llama.cpp / Loom) is 1.188× overall. Throughput (Loom / llama.cpp) is 1.208× on short single questions and 1.132× with images. The slower tail explains why the overall rate goes the other way. For the same synthetic final-status question with progressively longer state, median latency develops as follows.

| Input tokens | Loom ms | llama.cpp ms | Repetitions |
| ---: | ---: | ---: | ---: |
| 353 | 74.92 | 79.77 | 6 |
| 1,121 | 285.79 | 221.13 | 6 |
| 2,145 | 976.91 | 419.41 | 6 |
| 8,192 | 13,133.67 | 1,807.69 | 1, separate limit check |

The base full-attention kernel scans all keys per query in each of six blocks. Future profiling should start there and evaluate tiled, noncausal attention at fixed precision, then measure recurrent work, dispatch overhead and repeated image encoding across questions. No component timing, sustained load, concurrency, power draw or other GPUs were measured.

## Process startup and memory

Each engine started six times with both model files. Readiness covers process creation to the first successful health response with 20 ms polling. It includes the port's file hashing, Loom compilation and upload. llama.cpp has no extra in-process SHA-256 pass. The first request was always `en`. The second was `red`, the first image after the text request. These calls are separate from warm statistics. The OS page cache and driver caches could already be warm.

| Backend | Ready P50 / P95 ms | First text P50 / P95 ms | First image P50 / P95 ms | KFD max MiB | Peak host RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loom | 2744.46 / 2789.90 | 25.35 / 26.06 | 62.33 / 63.65 | 3518.17 | 2079.25 |
| llama.cpp | 1181.28 / 1263.48 | 41.13 / 42.38 | 151.19 / 188.91 | 4115.27 | 1539.18 |

Memory is the maximum across accepted timed processes. KFD is the sampled sum of that process's `vram_*` counters, so it can miss short peaks. RSS uses Linux `VmHWM` and includes mapped pages. The APU uses shared memory. The two columns are not additive.

## Limits and invalid input

The [text configuration](https://huggingface.co/vllm-sr/d3-nano/blob/8198c9f763b046605b2f4827b4999971fa2c92c4/config.json) and GGUF field `qwen35.context_length` both specify 262,144 positions. [Decision configuration](https://huggingface.co/vllm-sr/d3-nano/blob/8198c9f763b046605b2f4827b4999971fa2c92c4/decision_config.json) has `max_length: null`. We matched the [GGUF example](https://huggingface.co/vllm-sr/d3-nano-GGUF/tree/56a4b83f62b792430b36cfb3a02d47fe328068de) at 8,192 tokens per question, including template, state, question, options and images. Loom v0.1.0 sizes its scratch buffers and kernel bounds for that limit. Raising a single Python constant would be unsafe. Longer contexts and their decision quality are untested.

Both engines accepted exactly 8,192 tokens and rejected 8,193 with HTTP 400. At the limit, the top option matched and the maximum probability difference was 0.00003645. One and 255 choices worked, with the same winning key on each backend. Missing state, empty questions, unsupported type, zero or 256 choices, one or eleven score levels, malformed `noul`, invalid image URL and nine images gave 400 on both. Invalid PNG bytes yielded 400 on Loom and 500 on this llama.cpp build. Boundary tests ran separately and contribute no latency samples to the warm table.

## Reproduction

Tested on Linux x86-64 7.3.9-1-cachyos, AMD Ryzen AI MAX+ 395, Radeon 8060S Graphics (gfx1151), 124 GiB reported RAM, rocm-core 10.2-1.1, hip-runtime-amd 10.2-1, Python 3.13.16 and hrx-loom 0.3.0. Follow [setup](../README.md) and stop the example server. The normal downloader uses immutable Hugging Face URLs. The measured files included GGUFs and a tokenizer obtained via a public ModelScope mirror, verified against the same pinned SHA-256 values.

The comparison requires a HIP-enabled llama-server with [Decision 3.0 support](https://github.com/ggml-org/llama.cpp/pull/30383), mtmd and the log markers checked in [bench/run.py](../bench/run.py). The installed `llama.cpp-gfx1151 b13741-1` reported `13741 (2a1d7c7)`. See [binary and shared library hashes](sources.json) for the exact measured build. The source revision recorded for upstream b13741 is a code reference. Its commit differs from the packaged build string.

```sh
RUN="$(mktemp -d)"
python -m bench.run --models "$D3_MODELS" --llama /usr/bin/llama-server \
  --rounds 6 --wait 600 --out "$RUN/timed.json"
python -m bench.run --models "$D3_MODELS" --llama /usr/bin/llama-server \
  --rounds 1 --edges --wait 420 --out "$RUN/edges.json"
python -m bench.report "$RUN/timed.json" --edges "$RUN/edges.json" > "$RUN/results.json"
```

The runner starts and terminates its own processes on temporary loopback ports. It runs the standard Loom command and the following baseline, with a different port selected each time.

```sh
/usr/bin/llama-server -m "$D3_MODELS/d3-nano-Q8_0.gguf" \
  --mmproj "$D3_MODELS/mmproj-d3-nano-F16.gguf" \
  -c 8192 -b 8192 -ub 8192 -np 1 -ngl all --device ROCm0 --mmproj-device ROCm0 \
  --no-cache-prompt --cache-ram 0 --no-webui --host 127.0.0.1 --port "$PORT" \
  --no-warmup --verbosity 4 --alias vllm-sr/d3-nano
```

- One server and one client request at a time, alternating llama.cpp then Loom, with a 500 ms gap after shutdown. Each pair gets the same shuffled request order seeded by 395 plus the zero-based round. Engine order is fixed, so thermal or filesystem effects can bias results. Loom resets recurrent state for each question and never reuses prompt or image features. Baseline logs verified disabled prompt caching, zero cached tokens and no truncation.
- The timer uses `perf_counter_ns` from POST on a fresh loopback connection through reading the entire response. Client serialization and response JSON parsing are excluded. All server work, including image processing and each forward, is included. Percentiles use linear interpolation. Rates divide requests or total reported input tokens by the sum of measured request times. They exclude startup, warm-up, waits and client gaps. Multi-question prompts count repeated context each time.
- The baseline logged `vllm-d3`, 25/25 layers on GPU and ROCm0 for mtmd. Loom health reported the 8060S, 31 compiled kernels and 16,569 launches in a measured process. KFD compute occupancy was positive for Loom in 1,265 of 2,911 samples and for llama.cpp in 942 of 1,771.
- With `--wait`, the runner requires 20 consecutive quiet KFD readings 50 ms apart before each process. It polls occupancy at roughly 10 ms intervals during each process and retries an entire pair if either has other KFD clients active in over 2% of samples. No timed pairs were rejected. Two extra boundary pairs were rejected and rerun. No other active KFD clients were observed in the 4,682 accepted timing samples or the retained boundary pair. The board-wide busy indicator read 100% before every timed process, even with zero observed KFD compute. Sampling cannot rule out other work or guarantee exclusive access. Clocks and power were uncontrolled. Small samples, especially cold P95, carry substantial uncertainty.
