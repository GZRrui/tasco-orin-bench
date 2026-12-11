# TASCO Jetson AGX Orin 板测包

固定链路预算下的 TASCO 星上编码器。ONNX 输入为 FP32 image，形状为 1 × 4 × 640 × 640，通道顺序 B/G/R/NIR，范围 [0,1]。输出 symbols 每张图包含 8,192 个复符号。TensorRT engine 在目标 Orin 上用 FP16 构建。

## 下载

仓库有访问权限的协作者可在 [Release v0.1.0](https://github.com/GZRrui/tasco-orin-bench/releases/tag/v0.1.0) 下载任一模型包。也可用以下命令在板端或中转机下载。两个 ZIP 可同时解压到同一目录，各有独立校验清单。

~~~bash
git clone https://github.com/GZRrui/tasco-orin-bench.git
cd tasco-orin-bench
gh release download v0.1.0 --repo GZRrui/tasco-orin-bench \
  --pattern 'tasco-orin-random-g0-v0.1.0.zip' --pattern 'tasco-orin-trained-b16-v0.1.0.zip'
sha256sum -c release/SHA256SUMS.txt
mkdir -p board-models
unzip -q tasco-orin-random-g0-v0.1.0.zip -d board-models
unzip -q tasco-orin-trained-b16-v0.1.0.zip -d board-models
(cd board-models && sha256sum -c SHA256SUMS-random_g0.txt && sha256sum -c SHA256SUMS-trained_b16.txt)
~~~

- **random_g0** 含九个随机权重图。B1/B2/B3、E1/E2/E3 单换语义，以及 E1/E2/E3 同换语义和 JSCC。用于结构预筛。
- **trained_b16** 含 B1/B2/B3、E1/E2/E3 的最佳检查点导出，统一 B=16、seed 42。用于对入围结构用训练权复测。B32 历史训练沿用相同编码器拓扑。
- [模型清单](release/models.json) 含模型 SHA-256、输入输出和训练检查点轮次。所有 ONNX 均为自包含静态 opset 17。

## 在 Orin 跑 15 W

需要 JetPack 环境、TensorRT 的 trtexec、tegrastats、Bash、Python 3 和可切换功耗模式的 sudo 权限。先查看该板的 nvpmodel 配置，从列表选出 15 W 模式编号。不同板型的编号可能不同。

~~~bash
grep -E 'POWER_MODEL.*(ID|NAME)' /etc/nvpmodel.conf
sudo nvpmodel -q --verbose

# 把 NVP_MODE 替换为该板的 15 W 模式编号
read -r -p '15 W nvpmodel 模式编号: ' NVP_MODE
bash deploy/jetson/run_bench.sh board-models/random_g0 "$NVP_MODE" artifacts/benchmarks/g0-15w
~~~

可用单个模型先做试跑，将第一个参数换成 board-models/trained_b16/b2_swin_narrow_64k2/model.onnx 等实际文件名。脚本会设定 nvpmodel 和 jetson_clocks，保存构建日志、VDD_IN 功率、p50/p95/p99 GPU 时延、总/增量 mJ/图和逐层 profile。默认 trtexec 使用生成输入和 GPU 驻留计时。要报告真实图应用端到端时延，使用相同输入与预处理另测。

比较时保持板型、JetPack/TensorRT、功耗模式、时钟及散热条件一致。先试跑一图核对 VDD_IN 和原始时序，再批量跑，优先比较 B1/B2/B3 与 E1/E2。重复试验使用独立输出目录。协作者回传 summary.json、板卡环境文件和必要的原始日志；engine.plan 可以在各板重建。

训练权 E1 图在折叠后经过逐图 6-bit Round 时，导出检查的单张合成输入出现最大发送符号绝对差约 0.0149。板测时保留 E1 的时延与功耗记录，任务精度用真实图单独核对 PyTorch 与 TensorRT 的量化码和输出。

[计时与能耗口径](deploy/jetson/README.md) · [模型配置与哈希](release/models.json)
