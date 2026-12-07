#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/smartrain-learn-smoke"
python3 -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
export SMART_TRAIN_LEARN_DEVICE=cpu
export PYTHONUTF8=1
smartrain learn doctor --json > doctor-cpu.json
pytest -m "learn and not learn_gpu and not learn_slow" -q | tee pytest-cpu.txt
smartrain learn start ult_01_dataset --root /tmp/st-learn
smartrain learn check --device cpu --root /tmp/st-learn | tee check-ult01.txt
smartrain learn start st_01_workspace --root /tmp/st-learn
smartrain learn check --device cpu --root /tmp/st-learn | tee check-st01.txt
SMART_TRAIN_LEARN_NO_BROWSER=1 smartrain learn ui --no-browser --port 8765 --root /tmp/st-learn >/tmp/learn-ui.log 2>&1 &
UI_PID=$!
sleep 2
python - <<'PY'
from http.client import HTTPConnection
conn = HTTPConnection("127.0.0.1", 8765, timeout=5)
conn.request("GET", "/", headers={"Host": "127.0.0.1"})
print("ui", conn.getresponse().status)
PY
kill "$UI_PID" || true
if python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo GPU_PRESENT > GPU_PRESENT
else
  echo SKIPPED_NO_CUDA > SKIPPED_NO_CUDA
fi
echo REMOTE_OK
