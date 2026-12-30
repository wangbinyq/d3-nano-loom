# d3-nano-loom

Local [Decision 3.0 d3-nano](https://huggingface.co/vllm-sr/d3-nano) inference on the AMD Radeon 8060S (gfx1151). This base release compiles **31 Loom GPU kernels** and serves text, structured JSON and images at `POST /v1/systemone`. It returns typed answers with probabilities. Each question gets one complete forward pass and produces zero generated tokens.

[中文说明](docs/zh.md) · [Measurements](docs/benchmarks.md) · [Source revisions and SHA-256](docs/sources.json) · [License and attribution](NOTICE)

On the [synthetic benchmark](docs/benchmarks.md) the two GPU backends agreed on 138/138 top options across six runs. Mixed P50 was 57.53 ms on Loom and 68.36 ms on llama.cpp. Long prompts cost more on Loom, bringing the overall serial throughput ratio to **0.77×**.

## Run locally

Use Linux x86-64 with glibc 2.39 or newer, a working AMD GPU driver, access to KFD and the render node, ROCm's `libamdhip64.so` on the library path, Python 3.13 and curl. This implementation targets **gfx1151 on HIP device 0**. Allow about 3.1 GiB of disk space for the four model inputs plus environment space. The measured GPU allocation is around 3.5 GiB.

```sh
git clone --branch v0.1.0 https://github.com/wangbinyq/d3-nano-loom.git
cd d3-nano-loom
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export D3_MODELS="$PWD/../d3-nano-models"
python -m d3loom.assets "$D3_MODELS"
python -m d3loom.assets "$D3_MODELS" --verify
python -m d3loom.server --models "$D3_MODELS" --port 0
```

The downloader obtains `d3-nano-Q8_0.gguf` and `mmproj-d3-nano-F16.gguf` from [vllm-sr/d3-nano-GGUF](https://huggingface.co/vllm-sr/d3-nano-GGUF) and `tokenizer.json` and `decision_config.json` from the original model. It checks each size and SHA-256 before installing a missing file. A mismatched existing file raises an error. An existing verified directory works offline. Startup rechecks all four files. No downloaded model Python is executed.

The service binds only to `127.0.0.1` and prints its URL. In another terminal in the checkout, activate the same environment and set `D3_URL` to that URL. Stop the service with Ctrl+C.

```sh
. .venv/bin/activate
# Replace PORT with the number printed by the server.
D3_URL='http://127.0.0.1:PORT'
curl -fsS "$D3_URL/health"
curl -fsS "$D3_URL/v1/systemone" -H 'Content-Type: application/json' --data-binary @- <<'JSON'
{
  "model": "vllm-sr/d3-nano",
  "state": {"item":"speakers","note":"The left speaker is silent."},
  "questions": {
    "route": {"type":"choice","instructions":"Choose a team.",
              "criteria":{"billing":"Invoices","support":"Device faults"}},
    "fault": {"type":"noul","instructions":"Is there a device fault?"},
    "impact": {"type":"score","instructions":"How serious is this?",
               "criteria":["minor","partial failure","unusable"]}
  }
}
JSON
```

To change only the image, send three synthetic inputs in order. The first has no picture. The next two contain a red and a blue PNG, respectively.

```sh
for sample in no_image red blue; do
  python -c 'import json,sys; from bench.cases import corpus; print(json.dumps(corpus()[sys.argv[1]]))' "$sample" |
    curl -fsS "$D3_URL/v1/systemone" -H 'Content-Type: application/json' --data-binary @-
  printf '\n'
done
```

## Request contract

| Field | Meaning |
| --- | --- |
| `state` | Required JSON value. Null and the empty string render as `(empty)`. Object order and option order matter. |
| `questions` | Object with 1–64 named questions. Optional `instructions` default to the D3 selection prompt. |
| `choice` | `criteria` maps 1–255 nonempty option IDs to descriptions or null. Returns the winning key, probabilities and confidence. |
| `noul` | Optional `criteria` can describe `false` and `true`. The answer's `noul` is the probability of true. |
| `score` | `criteria` lists 2–10 distinct, nonempty levels. Returns their zero-based expected index, legend, probabilities and confidence. |
| `images` | Array of base64 data URLs with MIME types `image/png`, `image/jpeg` or `image/webp`. `files` is also accepted and comes first when both are supplied. |

The response contains `model`, `answers` indexed by question ID and `usage`. Input token counts sum the complete per-question prompts including image tokens. Confidence is one minus normalized entropy, with one for a single choice. Limits are 8,192 tokens **per question**, eight still images total, 16,777,216 decoded pixels per source, 12 MiB for the request body and one active request. Oversized prompts are rejected whole. Unknown fields, unsupported media, malformed images and duplicate JSON keys fail explicitly. Use the top-level image arrays. Chat attachments, URLs, paths, audio, video, streaming, batching across clients and generation are outside this release. The server is intended for trusted local input.

### Context length

The underlying [model configuration](https://huggingface.co/vllm-sr/d3-nano/blob/8198c9f763b046605b2f4827b4999971fa2c92c4/config.json) specifies 262,144 positions. The [upstream model card](https://huggingface.co/vllm-sr/d3-nano#serving-performance) includes a 32K text test on MI325X. This release implements and tests **8,192 tokens per question** on the 8060S, matching the official GGUF example. The budget includes instructions, options, template and image tokens. Longer inputs require changes to both kernel bounds and workspace allocation.

## Where computation happens

- [Loom source](d3loom/kernels) implements Q8_0 block decoding, projections, convolution, gated DeltaNet, normalization, SwiGLU, partial interleaved multimodal RoPE, noncausal grouped attention, the vision transformer and D3 code logits. [The forward pass](d3loom/model.py) dispatches the graph.
- The [host adapter](d3loom/gpu.py) invokes `loom-compile --target=amdgpu:gfx1151 --format=amdgpu-hsaco` and loads the resulting GPU code objects with HIP. Python handles GGUF offsets, tokenization, image decoding and resizing, position indices, scheduling, softmax and response formatting. There is no CPU inference fallback. llama.cpp is used only by the separate comparison harness.
- [Loom 0.3.0's decision protocol](https://github.com/ROCm/hrx-system/blob/e2c41a720363911c04606ce0f4417e2d55630352/loom/src/loom/service/finite/decision/protocol.c#L459-L470) defines `model`, `state` and `questions`. [The local HTTP adapter](d3loom/protocol.py) adds D3's null state, default prompt and image transport. Run the Python entry point above. A stock `loom-serve` card is not provided.

The text tower has 18 causal recurrent blocks and six full-attention blocks that see the entire question. Each fourth block uses eight query and two KV heads. The GGUF combines Q/K/V/gate and beta/alpha rows. At the final position the program gathers the relevant Q8_0 readout rows using the 255 official code IDs and normalizes only the offered options. The vision path consumes RGB pixels, runs both temporal patch projections, interpolates position embeddings, executes all 24 encoder blocks, merges 2×2 patches and copies the projected 2048-wide features into the prompt. Every question sees every supplied image.

[Kernel provenance](NOTICE) includes the adapted Q8_0 GEMM and online attention from aegisofpaean and the RDNA3 vision and recurrent kernels from loom-fun. D3 uses its own checkpoint, prompt, noncausal attention and answer-code head. No Clef schema head or chat decoder is present.

## Test

Stop the example server before measuring. With the environment above active, run the following from the checkout.

```sh
D3_TEST_GPU=1 D3_MODELS="$D3_MODELS" python -m unittest discover -v
```

Without either variable, discovery runs the lightweight protocol tests and marks hardware or model tests skipped. [The comparison guide](docs/benchmarks.md) describes the separate llama.cpp installation, exact flags, corpus, timings, memory and limitations.

## License

Apache-2.0 for this project. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for upstream notices and MIT portions. The model and tokenizer are downloaded separately under the upstream Apache-2.0 terms. This is an independent community port.
