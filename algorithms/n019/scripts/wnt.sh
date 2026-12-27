#!/usr/bin/env bash

set -euo pipefail

ROOT="${N019_OFFICIAL_ROOT:-}"
if [[ -z "$ROOT" ]]; then
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
ACTIVATE="${N019_ACTIVATE_SCRIPT:-$ROOT/scripts/env.sh}"
source "$ACTIVATE"
cd "$ROOT"

VPC_DATA="${N019_VPC_DATA:-$N019_OFFICIAL_DATA/vpc/data}"
BASE_VPC_DATA="${N019_WNT_BASE_VPC_DATA:-$VPC_DATA}"
MODELS="$N019_OFFICIAL_MODELS"
SUFFIX="${N019_DATA_SUFFIX:-_n019}"
RUN_NAME="${N019_RUN_NAME:-wnt}"
ATTACKS="${N019_WNT_ATTACKS:-I L}"
OUT="${N019_WNT_OUT:-$N019_OFFICIAL_RUNS/eval/$RUN_NAME}"
WNT_MODEL="${N019_WNT_MODEL:-$MODELS/wpro}"
WNT_S_MODEL="${N019_WNT_S_MODEL:-}"
EMBED_CACHE="${N019_WNT_EMBED_CACHE:-}"
CACHE_ARGS=()
if [[ -n "$EMBED_CACHE" ]]; then
  CACHE_ARGS=(--embed-cache "$EMBED_CACHE")
fi

mkdir -p "$OUT"

for attack in $ATTACKS; do
  model="$WNT_MODEL"
  case "$attack" in
    I) enroll_suffix="" ;;
    L) enroll_suffix="$SUFFIX" ;;
    S)
      enroll_suffix="$SUFFIX"
      if [[ -z "$WNT_S_MODEL" ]]; then
        echo "N019_WNT_S_MODEL must point to the fine-tuned S attack model" >&2
        exit 1
      fi
      model="$WNT_S_MODEL"
      ;;
    *)
      echo "Unknown W-NT attack $attack" >&2
      exit 1
      ;;
  esac
  for required_model in \
    "$model/config.json" \
    "$model/model.safetensors" \
    "$model/spk_embeddings.py"; do
    if [[ ! -f "$required_model" ]]; then
      echo "Missing W-NT model input for $attack: $required_model" >&2
      exit 1
    fi
  done
  if [[ "$attack" == "I" ]]; then
    enroll_root="$BASE_VPC_DATA"
  else
    enroll_root="$VPC_DATA"
  fi
  for gender in f m; do
    python -u -m n019.eval_wnt \
      --vpc-data-root "$VPC_DATA" \
      --enroll-dir "$enroll_root/libri_test_enrolls$enroll_suffix" \
      --trial-dir "$VPC_DATA/libri_test_trials_${gender}$SUFFIX" \
      --trials "$BASE_VPC_DATA/libri_test_trials_${gender}/trials" \
      --model "$model" \
      --device cuda \
      ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"} \
      --attack-label "$attack" \
      --out "$OUT/libri_test_trials_${gender}_${attack}.json"
  done
done

python - "$OUT" <<'PY'
import json
import os
import sys
from pathlib import Path

out = Path(sys.argv[1])
summary = {"attacks": {}}
expected_trials = {"f": 11744, "m": 9906}
suffixes = set()
for attack in os.environ.get("N019_WNT_ATTACKS", "I L").split():
    female = json.loads(
        (out / f"libri_test_trials_f_{attack}.json").read_text()
    )
    male = json.loads(
        (out / f"libri_test_trials_m_{attack}.json").read_text()
    )
    for gender, report in (("f", female), ("m", male)):
        if report.get("attack") != attack:
            raise SystemExit(
                f"Attack label mismatch for {gender}/{attack}: "
                f"{report.get('attack')!r}"
            )
        if int(report["trials"]) != expected_trials[gender]:
            raise SystemExit(
                f"Trial count mismatch for {gender}/{attack}: "
                f"{report['trials']} != {expected_trials[gender]}"
            )
        enrollment_name = Path(report["enroll_dir"]).name
        if attack == "I":
            if enrollment_name != "libri_test_enrolls":
                raise SystemExit(
                    f"I attack must use original enrollment: {enrollment_name}"
                )
        else:
            suffixes.add(
                enrollment_name.removeprefix("libri_test_enrolls")
            )
    summary["attacks"][attack] = {
        "female_eer_percent": female["eer_percent"],
        "male_eer_percent": male["eer_percent"],
        "mean_eer_percent": (
            female["eer_percent"] + male["eer_percent"]
        ) / 2,
        "female_trials": female["trials"],
        "male_trials": male["trials"],
    }
if len(suffixes) > 1:
    raise SystemExit(f"Inconsistent enrollment suffixes: {sorted(suffixes)}")
summary["suffix"] = suffixes.pop() if suffixes else ""
summary["status"] = "validated"
(out / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n",
    encoding="utf-8",
)
print(json.dumps(summary, indent=2))
PY
