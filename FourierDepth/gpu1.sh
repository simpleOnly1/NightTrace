#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
default_root=/080226/Nighttime_Depth_Estimation/NightTrace
if [[ -f "$default_root/models/depth_net.py" ]]; then
    export NIGHTTRACE="${NIGHTTRACE:-$default_root}"
else
    export NIGHTTRACE="${NIGHTTRACE:-$(dirname "$here")}"
fi
cd "$NIGHTTRACE"
# Select the physical nvidia-smi index, even if CUDA enumeration is reordered.
uuid=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == GPU-* && "$uuid" != *$'\n'* ]] || exit 1
export CUDA_VISIBLE_DEVICES="$uuid"
export OMP_NUM_THREADS=2
nvidia-smi -i 1 --query-gpu=index,name,uuid,memory.free --format=csv
mkdir -p "$here/runs"
exec 9>"$here/runs/gpu1.lock"
flock -n 9 || { echo "FourierDepth already running from this directory"; exit 1; }
log="$here/runs/gpu1-$(date +%Y%m%d-%H%M%S).log"
echo "Log $log"
python_bin="${PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    python_bin=$(command -v python || true)
fi
if [[ -z "$python_bin" && -x /opt/conda/bin/python ]]; then
    python_bin=/opt/conda/bin/python
fi
[[ -n "$python_bin" ]] || { echo "Python interpreter not found"; exit 1; }
exec "$python_bin" -u "$here/train.py" "$@" 2>&1 | tee -a "$log"
