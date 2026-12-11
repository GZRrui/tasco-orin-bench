#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
input=${1:?Usage: run_bench.sh <onnx directory or file> <nvpmodel mode ID> [output directory]}
mode=${2:?Specify the mode ID reported by nvpmodel for this board}
output=${3:-"$root/artifacts/benchmarks/mode_${mode}_$(date +%Y%m%d_%H%M%S)"}
trtexec=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}

if [[ -f "$input" ]]; then
    files=("$input")
elif [[ -d "$input" ]]; then
    input=$(cd -- "$input" && pwd)
    mapfile -d '' files < <(find "$input" -type f -name '*.onnx' -print0 | sort -z)
else
    echo "ONNX input was not found: $input" >&2
    exit 1
fi
if (( ${#files[@]} == 0 )); then
    echo "No ONNX files under $input" >&2
    exit 1
fi

mkdir -p -- "$output"
sudo nvpmodel -m "$mode"
sudo jetson_clocks
sudo nvpmodel -q --verbose > "$output/power_mode.txt"
sudo jetson_clocks --show > "$output/clocks.txt"
cat /etc/nv_tegra_release > "$output/l4t.txt"
dpkg-query -W '*nvinfer*' > "$output/tensorrt_packages.txt"

for model in "${files[@]}"; do
    if [[ -d "$input" ]]; then
        relative=${model#"$input/"}
    else
        relative=$(basename -- "$model")
    fi
    run_dir="$output/${relative%.onnx}"
    mkdir -p -- "$run_dir"
    engine="$run_dir/encoder.plan"
    "$trtexec" --onnx="$model" --fp16 --profilingVerbosity=detailed \
        --saveEngine="$engine" --skipInference > "$run_dir/build.log" 2>&1
    python3 "$here/measure.py" "$trtexec" "$engine" "$run_dir"
    "$trtexec" --loadEngine="$engine" --infStreams=1 --noDataTransfers --warmUp=2000 --duration=5 \
        --dumpProfile --separateProfileRun --dumpLayerInfo --exportProfile="$run_dir/profile.json" \
        --exportLayerInfo="$run_dir/layers.json" > "$run_dir/profile.log" 2>&1
done
