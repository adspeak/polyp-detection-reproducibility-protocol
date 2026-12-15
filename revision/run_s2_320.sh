#!/usr/bin/env bash
set -euo pipefail

P3="/root/autodl-tmp/paper3"
REPO="$P3/polyp-detection-reproducibility-protocol"
DATA="$P3/data/ldpolyp/data.yaml"
PROJ="$P3/runs_s2_320"
DOI="10.6084/m9.figshare.35316211"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

RUNS=""
for s in 42 43 44 45 46 47 48 49; do
  echo "[$(date '+%F %T')] === Training baseline320_seed${s} ==="
  python "$P3/tools/train_paper3.py" \
    --repo "$REPO" \
    --config baseline \
    --seed "$s" \
    --data "$DATA" \
    --imgsz 320 \
    --project "$PROJ" \
    --name "baseline320_seed${s}"
  RUNS="$RUNS $PROJ/baseline320_seed${s}"
done

echo "[$(date '+%F %T')] === Caching test & val predictions (imgsz=320) ==="
python "$P3/tools/cache_predictions.py" \
  --run-dirs $RUNS \
  --dataset "$P3/data/ldpolyp" \
  --splits test val \
  --out "$P3/evaluation/cache/ldpolyp" \
  --doi "$DOI"

echo "[$(date '+%F %T')] === Done! Cached files ==="
ls -lh "$P3/evaluation/cache/ldpolyp/test"/runs_s2_320__*.npz
