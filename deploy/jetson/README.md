# Jetson AGX Orin 64GB 基准

输入为静态 opset 17 编码器。脚本在板上用 TensorRT FP16 构建，分别执行正式计时和逐层诊断。记录实际 L4T、TensorRT 包、模式和时钟。JetPack 6.2 默认捆绑的 TensorRT 版本与论文所列 10.7 可能不同。

```bash
nvpmodel -q --verbose
bash deploy/jetson/run_bench.sh artifacts/onnx/round1 <nvpmodel_mode_id>
```

分别填入本板的 15 W 与 MAXN 模式编号。也可直接传入单个 ONNX，第三个参数可指定输出目录。用 `TRTEXEC` 覆盖可执行文件。默认输出为 `artifacts/benchmarks/mode_<编号>_<时间>/`，保留输入目录中的实验层级。

每个模型目录记录构建日志、时序、功率日志、`summary.json`、`profile.json`、`layers.json`。测量单流、batch 1 的 GPU 驻留输入。应用端到端时延按生产路径另测。

能耗用带时间戳的 VDD_IN 100 ms 采样，以推理日志为时间锚，按有效运行窗口与完成帧数估算。报告总能耗、增量能耗及论文式平均运行功率乘 GPU compute latency。正式对比采用稳定长窗并交错重复。历史日志用 `legacy/summarize.py` 复算。
