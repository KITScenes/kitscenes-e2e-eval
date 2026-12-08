#!/usr/bin/env bash
# SSR on the KITScenes evaluation set: both variants of the paper (non-temporal, temporal).
# Run in the SSR environment (inference/ssr/README.md) from the repository root:
#   KITSCENES_ROOT=/path/to/kitscenes bash inference/ssr/run.sh
# Writes outputs/ssr/{non_temporal,temporal}/predictions.jsonl. Overrides (environment variables):
#   EVAL_SET (data/kitscenes_e2e_val.json.gz), OUTPUT_DIR (outputs/ssr), SSR_DIR (models/SSR),
#   CHECKPOINT (models/checkpoints/ssr/ssr.pth), CUDA_VISIBLE_DEVICES (0),
#   GLOBAL_FRAME (rotated; keyframe = the frame of the paper's runs, see README.md)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SSR_COMMIT=9b17910e1f86c6f324583efd71045b3b8eb1819e   # PeidongLi/SSR, 2025-03-23
CHECKPOINT_URL='https://drive.google.com/uc?id=190YmrH4A8EpJphTTgOkj718Hw9lcxR2-'
CHECKPOINT_SHA256=c8a5c52ddd0c8cc6cb8ec16271598aaa7cd152a8b9dd8e9d1c912c91b451b455

EVAL_SET="$(realpath -m "${EVAL_SET:-$REPO/data/kitscenes_e2e_val.json.gz}")"
OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-$REPO/outputs/ssr}")"
export SSR_DIR="$(realpath -m "${SSR_DIR:-$REPO/models/SSR}")"
CHECKPOINT="$(realpath -m "${CHECKPOINT:-$REPO/models/checkpoints/ssr/ssr.pth}")"
GLOBAL_FRAME="${GLOBAL_FRAME:-rotated}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONDONTWRITEBYTECODE=1
: "${KITSCENES_ROOT:?set KITSCENES_ROOT to the dataset root}"

if [[ ! -d "$SSR_DIR/.git" ]]; then
    git clone https://github.com/PeidongLi/SSR.git "$SSR_DIR"
    git -C "$SSR_DIR" checkout --quiet "$SSR_COMMIT"
fi
if [[ "$(git -C "$SSR_DIR" rev-parse HEAD)" != "$SSR_COMMIT" ]]; then
    echo "warning: $SSR_DIR is not at the tested commit $SSR_COMMIT" >&2
fi

if [[ ! -s "$CHECKPOINT" ]]; then
    python -c 'import gdown' 2>/dev/null || { echo "the checkpoint download needs gdown: pip install gdown" >&2; exit 1; }
    mkdir -p "$(dirname "$CHECKPOINT")"
    python -m gdown "$CHECKPOINT_URL" --output "$CHECKPOINT.part" --continue
    echo "$CHECKPOINT_SHA256  $CHECKPOINT.part" | sha256sum --check --status \
        || { echo "checksum mismatch: $CHECKPOINT.part" >&2; exit 1; }
    mv "$CHECKPOINT.part" "$CHECKPOINT"
fi

for VARIANT in non_temporal temporal; do
    PAST=0; [[ $VARIANT == temporal ]] && PAST=2
    echo "== SSR $VARIANT ($PAST past frames)"
    python "$REPO/inference/ssr/run_ssr.py" --eval-set "$EVAL_SET" --checkpoint "$CHECKPOINT" \
        --out-dir "$OUTPUT_DIR/$VARIANT" --num-past-frames "$PAST" --global-frame "$GLOBAL_FRAME"
done
echo "Done. Evaluate with: kitscenes-e2e-eval table --predictions \\"
echo "    \"SSR (temporal)=$OUTPUT_DIR/temporal/predictions.jsonl\" \"SSR (non-temp.)=$OUTPUT_DIR/non_temporal/predictions.jsonl\""
