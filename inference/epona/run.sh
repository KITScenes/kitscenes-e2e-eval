#!/usr/bin/env bash
# Epona on the KITScenes evaluation set: 10 and 100 diffusion steps, each single-step and autoregressive.
# Run in the Epona environment (inference/epona/README.md) from the repository root:
#   KITSCENES_ROOT=/path/to/kitscenes bash inference/epona/run.sh
# Writes outputs/epona/{10,100}_steps/{single_step,autoreg}/predictions.jsonl. Overrides (environment variables):
#   EVAL_SET (data/kitscenes_e2e_val.json.gz), OUTPUT_DIR (outputs/epona), EPONA_DIR (models/Epona),
#   CHECKPOINT_DIR (models/checkpoints/epona), STEPS ("10 100"), CUDA_VISIBLE_DEVICES (0)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EPONA_COMMIT=69b24c55f5ab8b3ffde8fa55e9f833bfe64d2c68   # Kevin-thu/Epona, 2025-07-21
WEIGHTS_URL=https://huggingface.co/Kevin-thu/Epona/resolve/main

EVAL_SET="$(realpath -m "${EVAL_SET:-$REPO/data/kitscenes_e2e_val.json.gz}")"
OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-$REPO/outputs/epona}")"
export EPONA_DIR="$(realpath -m "${EPONA_DIR:-$REPO/models/Epona}")"
CHECKPOINT_DIR="$(realpath -m "${CHECKPOINT_DIR:-$REPO/models/checkpoints/epona}")"
STEPS="${STEPS:-10 100}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONDONTWRITEBYTECODE=1
: "${KITSCENES_ROOT:?set KITSCENES_ROOT to the dataset root}"

if [[ ! -d "$EPONA_DIR/.git" ]]; then
    git clone https://github.com/Kevin-thu/Epona.git "$EPONA_DIR"
    git -C "$EPONA_DIR" checkout --quiet "$EPONA_COMMIT"
fi
if [[ "$(git -C "$EPONA_DIR" rev-parse HEAD)" != "$EPONA_COMMIT" ]]; then
    echo "warning: $EPONA_DIR is not at the tested commit $EPONA_COMMIT" >&2
fi

fetch() {  # file, sha256
    local dest="$CHECKPOINT_DIR/$1"
    [[ -s "$dest" ]] && return
    mkdir -p "$CHECKPOINT_DIR"
    curl --fail --location --retry 3 --continue-at - --output "$dest.part" "$WEIGHTS_URL/$1"
    echo "$2  $dest.part" | sha256sum --check --status || { echo "checksum mismatch: $dest.part" >&2; exit 1; }
    mv "$dest.part" "$dest"
}
fetch epona_nuplan.pkl 49a3f228634690320970f3a31092381cd41bedc3c392502bd19ba7b455d6bed9
fetch dcae_td_20000.pkl aa3bda2db0c8aed2da4bc1d2e1c6ca5c2d28cdbf84dab79c6b899660d0741258

cd "$EPONA_DIR"   # run from the checkout, as Epona's own scripts are
for N in $STEPS; do
    echo "== Epona, $N diffusion steps"
    python "$REPO/inference/epona/run_epona.py" --eval-set "$EVAL_SET" --out-dir "$OUTPUT_DIR/${N}_steps" \
        --checkpoint "$CHECKPOINT_DIR/epona_nuplan.pkl" --vae-checkpoint "$CHECKPOINT_DIR/dcae_td_20000.pkl" \
        --num-sampling-steps "$N"
done
echo "Done: $OUTPUT_DIR/{$(echo $STEPS | tr ' ' ,)}_steps/{single_step,autoreg}/predictions.jsonl"
