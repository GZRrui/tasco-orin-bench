# Jetson AGX Orin 15 W 板测流程

从仓库根目录开始。按[首页下载说明](../../README.md#获取代码和模型)取模型，确认两份 SHA‑256 清单全部通过。整组对比使用同一块 AGX Orin、同一 JetPack/TensorRT 版本和一致的散热条件。记录板卡型号、内存、供电和风扇设置。

## 1. 查本板的 15 W 模式

需要 Bash、Python 3、trtexec、tegrastats 和可切换板卡功耗模式的 sudo 权限。根据本板实际配置选 15 W，模式编号以该板输出为准。若切换提示重启，重启后用 nvpmodel 再确认所选模式。 [NVIDIA AGX Orin 操作指南](https://docs.nvidia.com/jetson/agx-orin-devkit/user-guide/latest/howto.html)

~~~bash
command -v bash python3 tegrastats
export TRTEXEC=/usr/src/tensorrt/bin/trtexec
test -x "$TRTEXEC" && "$TRTEXEC" --help | head -n 8
sudo nvpmodel -q --verbose
grep -E 'POWER_MODEL.*(ID|NAME)' /etc/nvpmodel.conf
~~~

如果 trtexec 安装在其他位置，把 TRTEXEC 改为实际可执行文件的绝对路径。脚本会在所选功耗模式下执行 jetson_clocks，并为每次运行保存实际模式和时钟。

## 2. 先用 G0 B2 试跑

下面的命令块在同一个 Bash 会话执行。默认使用公开下载的模型。若使用 GitHub Release，改用注释中的模型目录和来源标识。

~~~bash
MODEL_DIR=board-models/hf
MODEL_SOURCE=hf:f06860771f19d1e09748345b568ec29d0aad2905
# MODEL_DIR=board-models/release
# MODEL_SOURCE=github-release:v0.1.0

read -r -p '输入本板的 15 W 模式编号: ' NVP_MODE
mkdir -p artifacts/benchmarks
OUT_ROOT=$(mktemp -d "artifacts/benchmarks/orin15w-$(date +%Y%m%d-%H%M%S)-XXXXXX")
{
  printf 'model_source=%s\nnvpmodel_id_requested=%s\n' "$MODEL_SOURCE" "$NVP_MODE"
  printf 'benchmark_commit=%s\n' "$(git rev-parse HEAD)"
  printf 'board_model='
  tr -d '\0' < /proc/device-tree/model
  printf '\n'
  free -h
} > "$OUT_ROOT/board_context.txt"

run_model() {
  local phase=$1 group=$2 model=$3 input target
  input="$MODEL_DIR/${group}__${model}.onnx"
  if [[ ! -f "$input" ]]; then
    input="$MODEL_DIR/$group/$model/model.onnx"
  fi
  if [[ ! -f "$input" ]]; then
    printf '找不到 %s / %s 的 ONNX\n' "$group" "$model" >&2
    return 2
  fi
  target="$OUT_ROOT/$phase/$model"
  mkdir -p "$target"
  sha256sum "$input" > "$target/input.sha256"
  if bash deploy/jetson/run_bench.sh "$input" "$NVP_MODE" "$target" \
      > "$target/runner.log" 2>&1; then
    printf '完成 %s / %s\n' "$phase" "$model"
  else
    local rc=$?
    printf '%s\t%s\t%s\n' "$phase" "$model" "$rc" >> "$OUT_ROOT/failures.tsv"
    printf '运行失败，查看 %s/runner.log 和模型构建日志\n' "$target" >&2
    return "$rc"
  fi
}

run_model smoke random_g0 b2_swin_narrow_64k2
find "$OUT_ROOT/smoke" -name summary.json -exec cat {} \;
~~~

确认试跑实际处于 15 W，能生成 summary.json，且稳态窗口内有 VDD_IN 样本。若构建失败或功率采样缺失，先查看 runner.log、build.log、run.log 和 run_power.log。修正环境后重新试跑，并保留失败日志。

## 3. 按顺序测 G0，再复测训练权重

**先测五个 G0 主对照。** B1 锚定全宽 Swin 成本，B2 对照同网格降宽，B3 对照同码率粗网格，E1/E2 是优先候选。某组失败时保留其日志，并检查问题后再继续。

~~~bash
core=(
  b1_swin_full_64k2 b2_swin_narrow_64k2 b3_swin_full_32k8
  e1_repmixer_64k2 e2_pconv_64k2
)
for model in "${core[@]}"; do
  run_model g0-core random_g0 "$model" || break
done
~~~

**再测四个 G0 补充对照。** E3 单换用于记录结构成本，三个双换图用于观察换掉 Swin JSCC 后的部署收益。

~~~bash
for model in e3_starnet_64k2 \
  e1_repmixer_64k2_sem_jscc e2_pconv_64k2_sem_jscc e3_starnet_64k2_sem_jscc
do
  run_model g0-extra random_g0 "$model" || break
done
~~~

**对主对照用训练权重重复测三轮。** 默认保留 B1/B2/B3 和 E1/E2。如果 E3 入围，可在数组 core 中加入 e3_starnet_64k2；当前训练权重包覆盖语义单换版本。每轮交错顺序，保持时钟、环境温度和散热一致。每个模型的计时和功率独立记录。

~~~bash
for rep in 1 2 3; do
  order=("${core[@]}")
  if (( rep % 2 == 0 )); then
    order=()
    for ((i=${#core[@]}-1; i>=0; i--)); do order+=("${core[i]}"); done
  fi
  for model in "${order[@]}"; do
    run_model "trained-r$rep" trained_b16 "$model" || break 2
  done
done
~~~

脚本以 batch 1、单推理流、生成输入和 GPU 驻留数据计时。正式计时和逐层 profile 分开运行。结果用于编码器时延和功耗比较。应用端到端时延及任务精度用代表性真实图另测。训练版权重 E1 的导出记录中，一张合成输入的发送符号最大绝对差约为 0.0149，任务复核时单独检查 PyTorch 与 TensorRT 的量化码和发送符号。

## 4. 回传结果

回传下列原始文件和每轮记录。每个模型目录包含一次测量的完整输出。

| 范围 | 文件 | 用途 |
|---|---|---|
| 整批 | board_context.txt、failures.tsv（如果存在） | 板型、模型来源版本、脚本提交、请求模式与失败清单 |
| 每次运行 | input.sha256、power_mode.txt、clocks.txt、l4t.txt、tensorrt_packages.txt | 核对模型、实际功耗模式、时钟和软件版本 |
| 每个模型 | summary.json、times.json、idle_power.log、run_power.log、run.log | 复核 p50/p95/p99 GPU 时延、吞吐、空闲/运行功率和总/增量 mJ/图 |
| 每个模型 | runner.log、build.log、profile.log、profile.json、layers.json | 定位构建错误、层级耗时、融合和算子开销 |

说明电源、散热环境、板端是否有其他负载，以及失败或热降频的时间段。保留各次重复结果。聚合时可用同一模型三轮的 p50/p95 和总/增量 mJ/图取中位数，原始摘要随包回传。脚本另记录论文对照口径的平均功率乘 GPU compute latency。

~~~bash
tar --exclude='*.plan' -czf "$OUT_ROOT.tar.gz" -C "$(dirname "$OUT_ROOT")" "$(basename "$OUT_ROOT")"
sha256sum "$OUT_ROOT.tar.gz" > "$OUT_ROOT.tar.gz.sha256"
printf '%s\n' "$OUT_ROOT.tar.gz" "$OUT_ROOT.tar.gz.sha256"
~~~

回传压缩包和校验文件。TensorRT engine 在目标板可重建，打包命令会排除 engine.plan。
