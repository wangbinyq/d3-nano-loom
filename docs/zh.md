# 在 Radeon 8060S 上运行 D3 Nano

这个版本用 AMD HRX Loom 实现 [vLLM Semantic Router 的 Decision 3.0 d3-nano](https://huggingface.co/vllm-sr/d3-nano)。支持中英文、结构化 JSON、图片和多问题。每题执行一次完整前向计算，直接给出选项概率或分数，生成 token 数为零。

## 本地运行

已在 Ryzen AI MAX+ 395、Radeon 8060S（gfx1151）和 Linux x86-64 上验证。需要 Python 3.13、glibc 2.39 或更新版本、curl、能访问 KFD 和渲染节点的 AMD GPU 驱动，以及可加载的 ROCm `libamdhip64.so`。使用 HIP 设备 0。模型文件约需 3.1 GiB 磁盘空间，另需 Python 环境空间。

```sh
git clone --branch v0.1.0 https://github.com/wangbinyq/d3-nano-loom.git
cd d3-nano-loom
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export D3_MODELS="$PWD/../d3-nano-models"
python -m d3loom.assets "$D3_MODELS"
python -m d3loom.assets "$D3_MODELS" --verify
D3_TEST_GPU=1 python -m unittest discover -v
python -m d3loom.server --models "$D3_MODELS" --port 0
```

下载器按[指定版本和 SHA-256](sources.json)获取 Q8_0 主模型、F16 视觉模型、分词器和决策配置。若四个文件已在指定目录，启动时会在本地校验，可离线运行。仓库不分发权重。

在另一个终端进入同一目录，将下方 PORT 换成服务输出的端口号。以下请求同时做分类、是非判断和评分。

```sh
. .venv/bin/activate
D3_URL='http://127.0.0.1:PORT'
curl -fsS "$D3_URL/health"
curl -fsS "$D3_URL/v1/systemone" -H 'Content-Type: application/json' --data-binary @- <<'JSON'
{
  "state": {"商品":"音箱","描述":"左侧完全没有声音。"},
  "questions": {
    "部门": {"type":"choice","instructions":"应由哪个部门处理？",
             "criteria":{"售后":"产品故障","财务":"账单问题"}},
    "故障": {"type":"noul","instructions":"需要排查设备故障吗？"},
    "影响": {"type":"score","instructions":"评估影响程度。",
             "criteria":["无影响","部分功能失效","完全不能使用"]}
  }
}
JSON
```

下方示例本地生成红图和蓝图，保持问题不变。依次观察无图、红图、蓝图的答案。

```sh
for sample in no_image red blue; do
  python -c 'import json,sys; from bench.cases import corpus; print(json.dumps(corpus()[sys.argv[1]]))' "$sample" |
    curl -fsS "$D3_URL/v1/systemone" -H 'Content-Type: application/json' --data-binary @-
  printf '\n'
done
```

自己的图片放在顶层 `images` 或 `files` 数组，每项形如 `data:image/png;base64,...`，省略处填入实际 Base64 数据。`files` 排在 `images` 前面。每题都能看到全部图片。退出时在服务终端按 Ctrl+C。

## 能力与限制

- `choice` 接受 1 至 255 项，保留输入顺序。`noul` 给出为真的概率。`score` 接受 2 至 10 级，返回从 0 开始的期望分。每次可传 1 至 64 个命名问题，依次执行。
- [基础模型](https://huggingface.co/vllm-sr/d3-nano/blob/8198c9f763b046605b2f4827b4999971fa2c92c4/config.json)配置为 262,144 个位置。[官方模型卡](https://huggingface.co/vllm-sr/d3-nano#serving-performance)有 MI325X 上的 32K 文本实测。本版按[官方 GGUF 示例](https://huggingface.co/vllm-sr/d3-nano-GGUF)限定每题 8,192 个 token，包含模板、状态、选项和图片。超限整次返回 400，不截断。多问的用量是各题之和。
- 最多八张静态 PNG、JPEG 或 WebP。单张原图最多 16,777,216 像素，极端宽高比受限，请求体最多 12 MiB。拒绝远程地址、视频、音频及损坏的图片。服务仅监听本机回环地址，适合可信的串行请求。
- 31 个 Loom 内核在 GPU 执行视觉编码、投影、文本混合网络和 D3 决策头。Python 调用 Loom 编译器，经 HIP 加载和提交内核，负责 HTTP、分词、解码缩放和概率整理。Loom 0.3.0 自带的决策协议缺少图片字段，本项目在本地扩展协议。启动入口是 `python -m d3loom.server`。运行推理无需 llama.cpp。

## 基准

使用本机 llama.cpp-gfx1151 b13741-1 作对照。每端 19 个合成请求、23 个问题，串行交替运行六轮。138 次问题比较的最高概率选项全部一致，552 个概率的平均绝对差为 0.000966，最大绝对差为 0.021342。18 个分数的平均绝对差为 0.015660。样本仅用于回归检查。

| 暖态混合请求 | P50 | P95 | 请求/秒 | KFD 峰值 |
| --- | ---: | ---: | ---: | ---: |
| Loom | 57.53 ms | 525.99 ms | 8.72 | 3518 MiB |
| llama.cpp | 68.36 ms | 293.03 ms | 11.33 | 4115 MiB |

图文请求的 P50 分别为 67.31 和 78.05 ms。长输入拖慢了 Loom，8,192 token 单次边界检查分别用时 13.13 和 1.81 秒。整体串行吞吐比为 0.77×，100× 是后续探索目标。详见[复现方法、误差和运行条件](benchmarks.md)、[逐项结果](results.json)及[许可证说明](../NOTICE)。
