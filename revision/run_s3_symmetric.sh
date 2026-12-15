#!/usr/bin/env bash
set -euo pipefail

P3="/root/autodl-tmp/paper3"
REPO="$P3/polyp-detection-reproducibility-protocol"
DATA="$P3/data/ldpolyp/data.yaml"
PROJ="$P3/runs_s3_symmetric"
DOI="10.6084/m9.figshare.35320576"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

RUNS=""
for s in 42 43 44 45 46 47 48 49; do
  for cfg in baseline p2; do
    echo "[$(date '+%F %T')] === Training ${cfg}_sym_seed${s} ==="
    python "$P3/tools/train_s3_symmetric.py" \
      --repo "$REPO" \
      --config "$cfg" \
      --seed "$s" \
      --data "$DATA" \
      --imgsz 1280 \
      --project "$PROJ" \
      --name "${cfg}_sym_seed${s}"
    RUNS="$RUNS $PROJ/${cfg}_sym_seed${s}"
  done
done

echo "[$(date '+%F %T')] === Caching test & val predictions (S3) ==="
python "$P3/tools/cache_predictions.py" \
  --run-dirs $RUNS \
  --dataset "$P3/data/ldpolyp" \
  --splits test val \
  --out "$P3/evaluation/cache/ldpolyp" \
  --doi "$DOI"

echo "[$(date '+%F %T')] === Done! S3 Cached files ==="
ls -lh "$P3/evaluation/cache/ldpolyp/test"/runs_s3_symmetric__*.npz
