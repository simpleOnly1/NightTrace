#!/usr/bin/env bash
set -euo pipefail
cd /080226/Nighttime_Depth_Estimation
export NIGHTTRACE="$PWD/NightTrace"
dest="$PWD/FourierDepth"
rev=7395bb1f558a865d5062587da853fe50b770daaa
url="https://raw.githubusercontent.com/simpleOnly1/NightTrace/$rev/FourierDepth"
for f in config/{nuscenes,robotcar}.yaml models/depth_net.py test.py; do
  [[ -f "$NIGHTTRACE/$f" ]] || { echo "Missing $NIGHTTRACE/$f"; exit 1; }
done
command -v flock >/dev/null
nvidia-smi -i 1 --query-gpu=index,name,memory.free --format=csv
stage=$(mktemp -d "$PWD/.fourier.XXXXXXXX")
trap 'rm -f -- "$stage/model.py" "$stage/train.py" "$stage/gpu1.sh"; rmdir "$stage"' EXIT
for f in model.py train.py gpu1.sh; do
  curl -fsSL --retry 3 --connect-timeout 15 --max-time 90 "$url/$f" -o "$stage/$f"
  if [[ -e "$dest/$f" ]] && ! cmp -s "$stage/$f" "$dest/$f"; then
    echo "Local file differs, leaving untouched: $dest/$f"; exit 1
  fi
done
bash -n "$stage/gpu1.sh"
python_bin="${PYTHON:-}"
if [[ -z "$python_bin" ]]; then
  python_bin=$(command -v python || true)
fi
if [[ -z "$python_bin" && -x /opt/conda/bin/python ]]; then
  python_bin=/opt/conda/bin/python
fi
[[ -n "$python_bin" ]] || { echo "Python interpreter not found"; exit 1; }
"$python_bin" - "$stage" <<'PY'
import sys, pathlib
for p in pathlib.Path(sys.argv[1]).glob("*.py"):
    compile(p.read_bytes(), str(p), "exec")
PY
mkdir -p "$dest/runs"
for f in model.py train.py gpu1.sh; do
  if [[ ! -e "$dest/$f" ]]; then
    mode=0644
    [[ "$f" == gpu1.sh ]] && mode=0755
    install -m "$mode" "$stage/$f" "$dest/$f"
  fi
done
cd "$dest"
export FOURIERDEPTH_REVISION="$rev"
log=$(mktemp "$dest/runs/start-XXXXXXXX.log")
nohup bash ./gpu1.sh "$@" >"$log" 2>&1 </dev/null &
pid=$!
echo "Launcher PID=$pid, output=$log"
for ((i=0;i<90;i++)); do
  if ! kill -0 "$pid" 2>/dev/null; then
    tail -60 "$log"
    wait "$pid"
    exit $?
  fi
  if grep -Eq '^step=[0-9]+ ' "$log"; then
    tail -12 "$log"
    exit 0
  fi
  sleep 2
done
tail -20 "$log"
echo "Still running, optimizer step not yet confirmed. Check $log"
