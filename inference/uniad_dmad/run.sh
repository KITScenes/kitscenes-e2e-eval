#!/usr/bin/env bash
# UniAD or DMAD on the KITScenes evaluation set.
# Run in the UniAD/DMAD environment (inference/uniad_dmad/README.md) from the repository root:
#   MODEL=dmad  KITSCENES_ROOT=/path/to/kitscenes bash inference/uniad_dmad/run.sh
#   MODEL=uniad KITSCENES_ROOT=/path/to/kitscenes bash inference/uniad_dmad/run.sh
# Writes outputs/<model>/predictions.jsonl. Overrides (environment variables):
#   EVAL_SET (data/kitscenes_e2e_val.json.gz), OUTPUT_DIR (outputs/<model>), MODEL_DIR (models/<UniAD|DMAD>),
#   CHECKPOINT_DIR (models/checkpoints/<model>), CUDA_VISIBLE_DEVICES (0),
#   GLOBAL_FRAME (rotated; keyframe = the frame of the paper's runs, see README.md)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="${MODEL:?set MODEL=uniad or MODEL=dmad}"
ANCHORS_URL=https://github.com/OpenDriveLab/UniAD/releases/download/v1.0/motion_anchor_infos_mode6.pkl
ANCHORS_SHA256=45761de4a965c590318987f43af7e7f50b8e043f9a2832a91246f4fd39bb57bb
case "$MODEL" in
    uniad)
        NAME=UniAD; URL=https://github.com/OpenDriveLab/UniAD.git
        COMMIT=532fc330151758c5e345aef74d2a1bf1042e50ab          # UniAD v1, main
        WEIGHTS=uniad_base_e2e.pth; WEIGHTS_URL=https://github.com/OpenDriveLab/UniAD/releases/download/v1.0.1/uniad_base_e2e.pth
        WEIGHTS_SHA256=0ad0c2f5dc9788a41c313305779ea49346aeb742d1f6bb5ad25c46f9beffc990 ;;
    dmad)
        NAME=DMAD; URL=https://github.com/shenyinzhe/DMAD.git
        COMMIT=34286b60822a5345cdea4d061a9c4f3d19d0c858
        WEIGHTS=dmad_stage2.pth; WEIGHTS_URL=https://github.com/shenyinzhe/DMAD/releases/download/v1.0/dmad_stage2.pth
        WEIGHTS_SHA256=51c27c40be4b56c6978a1ca2f53931c747e5f5736c2b51e920939324d1d3664e ;;
    *) echo "MODEL must be uniad or dmad, got: $MODEL" >&2; exit 2 ;;
esac

EVAL_SET="$(realpath -m "${EVAL_SET:-$REPO/data/kitscenes_e2e_val.json.gz}")"
OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-$REPO/outputs/$MODEL}")"
MODEL_DIR="$(realpath -m "${MODEL_DIR:-$REPO/models/$NAME}")"
CHECKPOINT_DIR="$(realpath -m "${CHECKPOINT_DIR:-$REPO/models/checkpoints/$MODEL}")"
GLOBAL_FRAME="${GLOBAL_FRAME:-rotated}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONDONTWRITEBYTECODE=1
: "${KITSCENES_ROOT:?set KITSCENES_ROOT to the dataset root}"

if [[ ! -d "$MODEL_DIR/.git" ]]; then
    git clone "$URL" "$MODEL_DIR"
    git -C "$MODEL_DIR" checkout --quiet "$COMMIT"
    if [[ "$MODEL" == uniad ]]; then   # test-time guards for inputs without nuScenes labels
        git -C "$MODEL_DIR" apply "$REPO/inference/uniad_dmad/uniad.patch"
    fi
fi
if [[ "$(git -C "$MODEL_DIR" rev-parse HEAD)" != "$COMMIT" ]]; then
    echo "warning: $MODEL_DIR is not at the tested commit $COMMIT" >&2
fi

fetch() {  # file, url, sha256
    local dest="$CHECKPOINT_DIR/$1"
    [[ -s "$dest" ]] && return
    mkdir -p "$CHECKPOINT_DIR"
    curl --fail --location --retry 3 --continue-at - --output "$dest.part" "$2"
    echo "$3  $dest.part" | sha256sum --check --status || { echo "checksum mismatch: $dest.part" >&2; exit 1; }
    mv "$dest.part" "$dest"
}
fetch "$WEIGHTS" "$WEIGHTS_URL" "$WEIGHTS_SHA256"
fetch motion_anchor_infos_mode6.pkl "$ANCHORS_URL" "$ANCHORS_SHA256"

# mmcv's config parser (yapf) caches a grammar file on first use; parallel first runs can corrupt it
python -c 'from yapf.yapflib.yapf_api import FormatCode; FormatCode("x = 1\n")'
cd "$MODEL_DIR"
python "$REPO/inference/uniad_dmad/run_uniad_dmad.py" --model "$MODEL" --model-dir "$MODEL_DIR" \
    --checkpoint "$CHECKPOINT_DIR/$WEIGHTS" --anchors "$CHECKPOINT_DIR/motion_anchor_infos_mode6.pkl" \
    --eval-set "$EVAL_SET" --out-dir "$OUTPUT_DIR" --global-frame "$GLOBAL_FRAME"
echo "Done. Evaluate with: kitscenes-e2e-eval evaluate --predictions $OUTPUT_DIR/predictions.jsonl"
