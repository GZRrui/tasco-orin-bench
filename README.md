# TASCO Jetson AGX Orin 板测包

固定链路预算下的 TASCO 星上编码器。ONNX 的 image 输入为 FP32、1 × 4 × 640 × 640，通道顺序 B/G/R/NIR，归一化到 [0,1]。symbols 输出每张图包含 8,192 个复符号。TensorRT FP16 engine 在目标 Orin 上构建。

## 获取代码和模型

先用有仓库访问权限的 GitHub 账号克隆本仓库。

~~~bash
git clone https://github.com/GZRrui/tasco-orin-bench.git
cd tasco-orin-bench
~~~

推荐从 [Hugging Face 公开模型仓库](https://huggingface.co/GZRrui/tasco-orin-models) 下载。模型可匿名下载，下列命令固定到已验签的发布提交。板上没有 hf 时，可以在中转机下载并校验，再把整个 board-models/hf 目录传到板上，并在板上重复校验。 [hf 下载命令](https://huggingface.co/docs/huggingface_hub/en/package_reference/cli#hf-download)

~~~bash
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download GZRrui/tasco-orin-models \
  --revision f06860771f19d1e09748345b568ec29d0aad2905 \
  --local-dir board-models/hf
(
  cd board-models/hf &&
  sha256sum -c SHA256SUMS-random_g0.txt &&
  sha256sum -c SHA256SUMS-trained_b16.txt
)
~~~

| 文件前缀 | 数量 | 用途 |
|---|---:|---|
| random_g0__ | 9 | 用随机权重筛查 TensorRT 构建和结构成本，覆盖 B1/B2/B3 与 E1–E3 的语义单换、语义和 JSCC 双换 |
| trained_b16__ | 6 | 用 B1/B2/B3、E1–E3 的 B=16、seed 42 最佳权重复测 |

也可用 [GitHub Release v0.1.0](https://github.com/GZRrui/tasco-orin-bench/releases/tag/v0.1.0) 下载两个 ZIP。两个渠道的 ONNX 字节一致，Hugging Face 按前缀命名，ZIP 内按组别和模型分目录。 [模型配置与哈希](release/models.json)

<details>
<summary>GitHub Release 下载和校验命令</summary>

~~~bash
gh release download v0.1.0 --repo GZRrui/tasco-orin-bench \
  --pattern 'tasco-orin-random-g0-v0.1.0.zip' \
  --pattern 'tasco-orin-trained-b16-v0.1.0.zip'
sha256sum -c release/SHA256SUMS.txt
mkdir -p board-models/release
unzip -q tasco-orin-random-g0-v0.1.0.zip -d board-models/release
unzip -q tasco-orin-trained-b16-v0.1.0.zip -d board-models/release
(
  cd board-models/release &&
  sha256sum -c SHA256SUMS-random_g0.txt &&
  sha256sum -c SHA256SUMS-trained_b16.txt
)
~~~

</details>

## 在 Orin 跑 15 W

**先跑 G0 B2 验证板端环境，再测 G0 B1/B2/B3/E1/E2。** 其余四个 G0 图补齐结构预筛。用训练权重复测基线和入围结构，回传脚本生成的时延、功耗、逐层分析和环境记录。

[协作者板测流程与回传清单](deploy/jetson/README.md)
