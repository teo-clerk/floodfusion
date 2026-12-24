#!/usr/bin/env bash
# Read-only progress of scripts/igarss27_r3_seeds.sh; safe to run over SSH at any time.
cd "$(dirname "$0")/.."
STATE="${STATE:-$HOME/.local/state/igarss27-r3}"
echo "service: $(systemctl --user is-active igarss27-r3.service)"
tail -n 4 "$STATE/status.log" 2>/dev/null
for seed in 43 44; do for f in 0 1 2 3 4; do
  d=runs/igarss27/r3_seed$seed/kfold/fold$f/row21_fusion_context_seasonal/seed$seed
  [ -f "$d/run.json" ] || continue
  python3 - "$d" "seed $seed fold$f" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); rec = json.loads((d / "run.json").read_text())
m = d / "metrics.jsonl"; n = len(m.read_text().splitlines()) if m.is_file() else 0
print(f"{sys.argv[2]}: {rec['status']}, {n} epochs (max 30, stops early)")
PY
done; [ ! -f "runs/igarss27/r3_seed$seed/scores.json.gz" ] || echo "seed $seed: scored"; done
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
