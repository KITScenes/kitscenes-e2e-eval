#!/usr/bin/env bash
# Alpamayo 1, Alpamayo 1.5 or Alpamayo 2 Edge (NVIDIA) on the KITScenes evaluation set.
# Run in the model's environment (inference/alpamayo/README.md) from the repository root, with the camera rig
# that make_rig.py writes from your copy of PhysicalAI-AV:
#   MODEL=alpamayo1      RIG=paiav_rig.json KITSCENES_ROOT=/path/to/kitscenes bash inference/alpamayo/run.sh
#   MODEL=alpamayo1_5    RIG=paiav_rig.json KITSCENES_ROOT=/path/to/kitscenes bash inference/alpamayo/run.sh
#   MODEL=alpamayo2_edge RIG=paiav_rig.json KITSCENES_ROOT=/path/to/kitscenes bash inference/alpamayo/run.sh
# Writes outputs/<model>[_command][_stitched]/predictions.jsonl and reasoning.jsonl. Overrides (environment
# variables): NAV (none; command for Alpamayo 2 Edge, which needs it), CAMERAS (single or stitched),
# EVAL_SET (data/kitscenes_e2e_val.json.gz), OUTPUT_DIR, CODE_DIR (models/<upstream repository>),
# REVISION (the tested weights), CUDA_VISIBLE_DEVICES (0). Arguments are passed on to run_alpamayo.py.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="${MODEL:?set MODEL to alpamayo1, alpamayo1_5 or alpamayo2_edge}"

# upstream code (Apache-2.0) and weights (OpenMDW-1.1, gated on Hugging Face) the results were produced with
case "$MODEL" in
    alpamayo1)
        URL=https://github.com/NVlabs/alpamayo.git COMMIT=11a0e01c13a5622377c45ee37d653351453ec43b
        DEFAULT_CODE=alpamayo PACKAGE=alpamayo_r1 DEFAULT_NAV=none
        DEFAULT_REVISION=3300d8ff0d06f688dd15cf1a10bf1da821f2b190 ;;      # nvidia/Alpamayo-R1-10B
    alpamayo1_5)
        URL=https://github.com/NVlabs/alpamayo1.5.git COMMIT=36aeb4c5938cbc2eb2aed33b22434773da4ab639
        DEFAULT_CODE=alpamayo1.5 PACKAGE=alpamayo1_5 DEFAULT_NAV=none
        DEFAULT_REVISION=b12f967150b28ca76775aadc89a6dcc3140041bc ;;      # nvidia/Alpamayo-1.5-10B
    alpamayo2_edge)
        URL=https://github.com/NVlabs/alpamayo2-edge.git COMMIT=02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e
        DEFAULT_CODE=alpamayo2-edge PACKAGE=alpamayo2_edge DEFAULT_NAV=command
        DEFAULT_REVISION=b92b6aa326bd3e2235db28f248ad5a30b5890e64 ;;      # nvidia/Alpamayo2-Edge
    *) echo "MODEL must be alpamayo1, alpamayo1_5 or alpamayo2_edge" >&2; exit 2 ;;
esac
NAV="${NAV:-$DEFAULT_NAV}"
CAMERAS="${CAMERAS:-single}"
REVISION="${REVISION:-$DEFAULT_REVISION}"
NAME="$MODEL"
[[ "$NAV" == command && "$MODEL" != alpamayo2_edge ]] && NAME="${NAME}_command"
[[ "$CAMERAS" == stitched ]] && NAME="${NAME}_stitched"
EVAL_SET="$(realpath -m "${EVAL_SET:-$REPO/data/kitscenes_e2e_val.json.gz}")"
OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-$REPO/outputs/$NAME}")"
CODE_DIR="$(realpath -m "${CODE_DIR:-$REPO/models/$DEFAULT_CODE}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONDONTWRITEBYTECODE=1
: "${KITSCENES_ROOT:?set KITSCENES_ROOT to the dataset root}"
: "${RIG:?set RIG to the camera rig JSON of make_rig.py (needs your copy of PhysicalAI-AV, see the README)}"
if [[ ! -s "$RIG" ]]; then
    echo "no camera rig at $RIG: run inference/alpamayo/make_rig.py on your copy of PhysicalAI-AV first" >&2
    exit 1
fi

if [[ ! -d "$CODE_DIR/.git" ]]; then
    git clone "$URL" "$CODE_DIR"
    git -C "$CODE_DIR" checkout --quiet "$COMMIT"
fi
if [[ "$(git -C "$CODE_DIR" rev-parse HEAD)" != "$COMMIT" ]]; then
    echo "warning: $CODE_DIR is not at the tested commit $COMMIT" >&2
fi

# the environment must run the model from this checkout (installed editable, see the README)
FOUND="$(python -c "import $PACKAGE, os; print(os.path.abspath(list($PACKAGE.__path__)[0]))" 2>/dev/null || true)"
if [[ "$FOUND" != "$CODE_DIR"/* ]]; then
    echo "import $PACKAGE resolves to '${FOUND:-nothing}', expected a folder in $CODE_DIR (wrong environment?)" >&2
    exit 1
fi

python "$REPO/inference/alpamayo/run_alpamayo.py" --model "$MODEL" --nav "$NAV" --cameras "$CAMERAS" \
    --eval-set "$EVAL_SET" --out-dir "$OUTPUT_DIR" --rig "$RIG" --revision "$REVISION" "$@"
