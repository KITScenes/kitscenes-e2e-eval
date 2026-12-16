#!/usr/bin/env bash
# TransFuser, LTF or DiffusionDrive (NAVSIM) on the KITScenes evaluation set.
# Run in the model's environment (inference/navsim/README.md) from the repository root:
#   MODEL=transfuser     KITSCENES_ROOT=/path/to/kitscenes bash inference/navsim/run.sh
#   MODEL=ego_status_mlp KITSCENES_ROOT=/path/to/kitscenes bash inference/navsim/run.sh
#   MODEL=ltf            KITSCENES_ROOT=/path/to/kitscenes bash inference/navsim/run.sh
#   MODEL=diffusiondrive KITSCENES_ROOT=/path/to/kitscenes bash inference/navsim/run.sh
# Writes outputs/<model>/predictions.jsonl. Overrides (environment variables):
#   EVAL_SET (data/kitscenes_e2e_val.json.gz), OUTPUT_DIR (outputs/<model>), CODE_DIR (models/navsim or
#   models/DiffusionDrive), CHECKPOINT_DIR (models/checkpoints/<model>), CUDA_VISIBLE_DEVICES (0)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="${MODEL:?set MODEL to transfuser, ltf, ego_status_mlp or diffusiondrive}"
NAVSIM_COMMIT=0a380a9063d7162ec93d0f51e9990ebac585f720           # autonomousvision/navsim
DIFFUSIONDRIVE_COMMIT=9b52ed0ec06b073d82d6f392ab084c7b301c8681   # hustvl/DiffusionDrive
HF=https://huggingface.co

case "$MODEL" in
    transfuser|ltf|ego_status_mlp)
        URL=https://github.com/autonomousvision/navsim.git COMMIT=$NAVSIM_COMMIT DEFAULT_CODE=navsim ;;
    diffusiondrive)
        URL=https://github.com/hustvl/DiffusionDrive.git COMMIT=$DIFFUSIONDRIVE_COMMIT DEFAULT_CODE=DiffusionDrive ;;
    *) echo "MODEL must be transfuser, ltf, ego_status_mlp or diffusiondrive" >&2; exit 2 ;;
esac
EVAL_SET="$(realpath -m "${EVAL_SET:-$REPO/data/kitscenes_e2e_val.json.gz}")"
OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-$REPO/outputs/$MODEL}")"
CODE_DIR="$(realpath -m "${CODE_DIR:-$REPO/models/$DEFAULT_CODE}")"
CHECKPOINT_DIR="$(realpath -m "${CHECKPOINT_DIR:-$REPO/models/checkpoints/$MODEL}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONDONTWRITEBYTECODE=1
: "${KITSCENES_ROOT:?set KITSCENES_ROOT to the dataset root}"

if [[ ! -d "$CODE_DIR/.git" ]]; then
    git clone "$URL" "$CODE_DIR"
    git -C "$CODE_DIR" checkout --quiet "$COMMIT"
fi
if [[ "$(git -C "$CODE_DIR" rev-parse HEAD)" != "$COMMIT" ]]; then
    echo "warning: $CODE_DIR is not at the tested commit $COMMIT" >&2
fi

fetch() {  # file, url, sha256
    local dest="$CHECKPOINT_DIR/$1"
    [[ -s "$dest" ]] && return
    mkdir -p "$CHECKPOINT_DIR"
    curl --fail --location --retry 3 --continue-at - --output "$dest.part" "$2"
    echo "$3  $dest.part" | sha256sum --check --status || { echo "checksum mismatch: $dest.part" >&2; exit 1; }
    mv "$dest.part" "$dest"
}
case "$MODEL" in
    transfuser)
        fetch transfuser_seed_0.ckpt "$HF/autonomousvision/navsim_baselines/resolve/main/transfuser/transfuser_seed_0.ckpt" \
            cfe7e2410a3409b3291e20b6b765e6b1a53cccd7ba5471f17dd0acb00e38faf3 ;;
    ltf)
        fetch ltf_seed_0.ckpt "$HF/autonomousvision/navsim_baselines/resolve/main/ltf/ltf_seed_0.ckpt" \
            d08e97ba6beb937412697d619171553041622859e026a06935a2e0e118e6309d ;;
    ego_status_mlp)
        fetch ego_status_mlp_seed_0.ckpt "$HF/autonomousvision/navsim_baselines/resolve/main/ego_status_mlp/ego_status_mlp_seed_0.ckpt" \
            87d75b0f43d077ac3531370d7cccac98656d4e9b5ce5fa6618e28b7358b3a86b ;;
    diffusiondrive)
        fetch diffusiondrive_navsim_88p1_PDMS.pth "$HF/hustvl/DiffusionDrive/resolve/main/diffusiondrive_navsim_88p1_PDMS" \
            008ffc39cc6c57ff9007025217e601f408818afa036c0bae4e543907993a005b
        fetch resnet34_a1_in1k_pytorch_model.bin "$HF/timm/resnet34.a1_in1k/resolve/main/pytorch_model.bin" \
            f6c1d7785b5d0e796a83f9643fe2cb952ac95740daa9fb2d5c8c6514fdadaeb3
        fetch kmeans_navsim_traj_20.npy \
            https://github.com/hustvl/DiffusionDrive/releases/download/DiffusionDrive_88p1_PDMS_Eval_file/kmeans_navsim_traj_20.npy \
            2d341e525d7882ee5e916c67d37bea571e4c793cf801f0fff3eff59d38b20d98 ;;
esac

# the checkout must win over any navsim package installed in the environment
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
FOUND="$(python -c 'import navsim, os; print(os.path.dirname(os.path.dirname(os.path.abspath(navsim.__file__))))')"
if [[ "$FOUND" != "$CODE_DIR" ]]; then
    echo "import navsim resolves to $FOUND, expected $CODE_DIR (wrong environment?)" >&2
    exit 1
fi

python "$REPO/inference/navsim/run_navsim.py" --model "$MODEL" --eval-set "$EVAL_SET" --out-dir "$OUTPUT_DIR" \
    --checkpoint-dir "$CHECKPOINT_DIR"
