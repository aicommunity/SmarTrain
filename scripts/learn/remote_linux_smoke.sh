#!/usr/bin/env bash
set -euo pipefail
HOST="${1:?user@host}"
OUT_DIR="${2:?output dir}"
REMOTE_DIR="${REMOTE_DIR:-$(ssh "$HOST" 'mktemp -d "$HOME/smartrain-learn.XXXXXXXX"')}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

mkdir -p "$OUT_DIR"
echo "Sync to $HOST:$REMOTE_DIR"
ssh "$HOST" "mkdir -p '$REMOTE_DIR'"
rsync -az --exclude /installer/.cache --exclude /installer/dist --exclude /build --exclude /dist --exclude .venv --exclude 'SmarTrain-Learn' --exclude verification-artifacts \
  --exclude .git --exclude '__pycache__' --exclude '.pytest_cache' \
  "$ROOT/" "$HOST:$REMOTE_DIR/"

ssh "$HOST" bash -s <<EOF
set -euo pipefail
cd "$REMOTE_DIR"
python3 -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
export SMART_TRAIN_LEARN_DEVICE=cpu
export PYTHONUTF8=1
export SMART_TRAIN_LEARN_ROOT="\$(mktemp -d "\$PWD/profile.XXXXXXXX")"
smartrain learn doctor --json > doctor-cpu.json
pytest -m "learn and not learn_gpu and not learn_slow" -q | tee pytest-cpu.txt
smartrain learn start st_01_workspace
smartrain learn check --device cpu | tee check-st01.txt
SMART_TRAIN_LEARN_NO_BROWSER=1 smartrain learn ui --no-browser --port 8765 >/tmp/learn-ui.log 2>&1 &
UI_PID=\$!
sleep 1
python - <<'PY'
from http.client import HTTPConnection
conn = HTTPConnection("127.0.0.1", 8765, timeout=5)
conn.request("GET", "/", headers={"Host": "127.0.0.1"})
print("ui_status", conn.getresponse().status)
PY
kill \$UI_PID || true
if python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"; then
  export SMART_TRAIN_LEARN_DEVICE=0
  export SMART_TRAIN_LEARN_RUN_GPU_TESTS=1
  python tools/learn/verify_cuda.py --root "\$SMART_TRAIN_LEARN_ROOT/cuda" | tee cuda.txt
else
  echo SKIPPED_NO_CUDA > SKIPPED_NO_CUDA
fi
EOF

scp "$HOST:$REMOTE_DIR/doctor-cpu.json" "$OUT_DIR/"
scp "$HOST:$REMOTE_DIR/pytest-cpu.txt" "$OUT_DIR/"
scp "$HOST:$REMOTE_DIR/check-st01.txt" "$OUT_DIR/"
if ssh "$HOST" "test -e '$REMOTE_DIR/cuda.txt'"; then
  scp "$HOST:$REMOTE_DIR/cuda.txt" "$OUT_DIR/"
else
  scp "$HOST:$REMOTE_DIR/SKIPPED_NO_CUDA" "$OUT_DIR/"
fi
echo "Remote smoke artifacts in $OUT_DIR"
