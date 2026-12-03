#!/usr/bin/env bash
# Entrypoint of the ToothGroupNetwork inference image.
#
#   docker run --gpus all <image> --case /data/scan.stl --save_path /data/out
#   hf jobs run --flavor t4-small <image> -- --case /app/input --save_path /app/output/teeth
#
# The scan may be STL, PLY or OBJ and may be a single file or a directory. Each
# scan is converted to the OBJ layout the upstream scripts expect
# (<case>/<case>_upper.obj), segmented, and written out as
#
#   <save_path>/<case>_upper.json       challenge-format per-vertex labels
#   <save_path>/<case>_upper_mask.ply   whole scan coloured by FDI label
#   <save_path>/<case>_upper_teeth/     one STL per predicted tooth
#
# Environment: CASE, SAVE_PATH, OUTPUT_DIR, MODEL (mid|final), JAW (auto|upper|lower),
#              UP_AXIS (auto|x|y|z|none), FLIP_Y (0|1), FLIP_ARCH (0|1), SPLIT (0|1),
#              CKPT_DIR, HF_UPLOAD_REPO, HF_UPLOAD_PATH, HF_TOKEN
set -euo pipefail

APP_DIR="${APP_DIR:-/app}"
TGN_DIR="${TGN_DIR:-${APP_DIR}/tgn}"
SCRIPT_DIR="${TGN_SCRIPTS:-/opt/tgn/scripts}"
CKPT_DIR="${CKPT_DIR:-${TGN_DIR}/ckpts}"
SAVE_PATH="${SAVE_PATH:-${OUTPUT_DIR:-/data}/teeth}"
MODEL="${MODEL:-mid}"
JAW="${JAW:-auto}"
UP_AXIS="${UP_AXIS:-auto}"
FLIP_Y="${FLIP_Y:-0}"
FLIP_ARCH="${FLIP_ARCH:-0}"
SPLIT="${SPLIT:-1}"
JOIN_DISTANCE="${JOIN_DISTANCE:-1.5}"
MIN_FACES="${MIN_FACES:-150}"
MIN_PIECE="${MIN_PIECE:-3.0}"
CASE_FILE="${CASE:-}"
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
ToothGroupNetwork — tooth instance segmentation & labelling (inference)

Usage:
  entrypoint.sh --case FILE --save_path DIR [options]
  entrypoint.sh --case DIR  --save_path DIR [options]   # batch
  entrypoint.sh <any command> [args...]                 # run something else
  entrypoint.sh selftest                                # check the image

Options:
  --case FILE|DIR    scan(s) to process: .stl, .ply or .obj
  --save_path DIR    where results are written (default /data/teeth)
  --model mid|final  mid = TestModel (fast, default); final = ensemble (slower)
  --jaw auto|upper|lower
                     jaw of the scan; auto reads it from the file name and
                     falls back to upper
  --up-axis auto|x|y|z|none
                     how to reach the challenge frame (X across the arch,
                     Y along it, Z height); auto returns the smallest extent to
                     Z and picks the less symmetric axis as the arch direction
  --flip-y           mirror the arch direction (swaps quadrant numbering)
  --flip-arch        rotate 180 deg about the arch axis (upper -> lower-like);
                     needed for some upper scans with braces / trimmed arches
  --no-split         do not write per-tooth STL files
  --join-distance MM merge instances of one FDI closer than this (default 1.5)
  --min-faces N      drop tooth pieces with fewer faces (default 150)
  --min-piece MM     drop tooth pieces whose bbox diagonal is under this (default 3.0)
  --ckpt_dir DIR     directory with the *.h5 checkpoints (default /app/tgn/ckpts)
  --help             this message

Environment:
  CASE, SAVE_PATH, OUTPUT_DIR, MODEL, JAW, UP_AXIS, FLIP_Y, SPLIT, CKPT_DIR,
  JOIN_DISTANCE, MIN_FACES, MIN_PIECE, HF_UPLOAD_REPO, HF_UPLOAD_PATH, HF_TOKEN
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --case) CASE_FILE="$2"; shift 2 ;;
        --save_path|--out|--output) SAVE_PATH="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --jaw) JAW="$2"; shift 2 ;;
        --up-axis|--up_axis) UP_AXIS="$2"; shift 2 ;;
        --flip-y|--flip_y) FLIP_Y=1; shift ;;
        --flip-arch|--flip_arch) FLIP_ARCH=1; shift ;;
        --no-split|--no_split) SPLIT=0; shift ;;
        --split) SPLIT=1; shift ;;
        --join-distance|--join_distance) JOIN_DISTANCE="$2"; shift 2 ;;
        --min-faces|--min_faces) MIN_FACES="$2"; shift 2 ;;
        --min-piece|--min_piece) MIN_PIECE="$2"; shift 2 ;;
        --ckpt_dir|--ckpt-dir|--checkpoints) CKPT_DIR="$2"; shift 2 ;;
        selftest) exec /usr/local/bin/toothgroup-selftest ;;
        bash|sh|python|python3) exec "$@" ;;
        --help|-h) usage; exit 0 ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

die() { echo "[entrypoint] ERROR: $*" >&2; exit 1; }

case "$MODEL" in
    mid)   MODEL_SCRIPT="${TGN_DIR}/inference_mid.py" ;;
    final) MODEL_SCRIPT="${TGN_DIR}/inference_final.py" ;;
    *) die "--model expects 'mid' or 'final', got: $MODEL" ;;
esac
case "$JAW" in auto|upper|lower) ;; *) die "--jaw expects auto|upper|lower, got: $JAW" ;; esac
[[ "$FLIP_Y" == "0" || "$FLIP_Y" == "1" ]] || die "FLIP_Y expects 0 or 1, got: $FLIP_Y"
[[ "$FLIP_ARCH" == "0" || "$FLIP_ARCH" == "1" ]] || die "FLIP_ARCH expects 0 or 1, got: $FLIP_ARCH"

[[ -f "$MODEL_SCRIPT" ]] || die "inference script not found: $MODEL_SCRIPT"

# --- checkpoints -----------------------------------------------------------------
required_ckpts=(0707_cosannealing_val.h5)
if [[ "$MODEL" == "mid" ]]; then
    required_ckpts+=(0711_bd_cbl_aug_test_val.h5)
else
    required_ckpts+=(
        0809_sched_v2_fixed_Flip\(fixed\)_weight0.1_val.h5
        0809_reverse_sched_v2_fixed_Flip\(fixed\)_weight0.1_val.h5
        0805_mask_model_val.h5
        0808_sched_fixed_tf_cbl_2.0_second_Flip_val.h5
        0809_reverse_sched_fixed_tf_cbl_2.0_second_Flip_val.h5
        0805_bd_cbl_normal_rand_crop_4608_val.h5
    )
fi
for ckpt in "${required_ckpts[@]}"; do
    [[ -s "${CKPT_DIR}/${ckpt}" ]] || die "checkpoint missing: ${CKPT_DIR}/${ckpt}"
done
# the upstream scripts load "ckpts/<name>.h5" relative to their working directory
[[ "$(realpath -m "$CKPT_DIR")" == "$(realpath -m "${TGN_DIR}/ckpts")" ]] \
    || die "CKPT_DIR must be ${TGN_DIR}/ckpts (the scripts use relative paths), got: $CKPT_DIR"

# --- input -----------------------------------------------------------------------
[[ -n "$CASE_FILE" ]] || { usage >&2; die "no --case given"; }
[[ -e "$CASE_FILE" ]] || die "input not found: $CASE_FILE"
CASE_FILE="$(realpath -m -- "$CASE_FILE")"
SAVE_PATH="$(realpath -m -- "$SAVE_PATH")"
mkdir -p "$SAVE_PATH"

scan_list=()
if [[ -d "$CASE_FILE" ]]; then
    mapfile -t scan_list < <(find "$CASE_FILE" -type f \
        \( -iname '*.stl' -o -iname '*.ply' -o -iname '*.obj' \) | sort)
    [[ ${#scan_list[@]} -gt 0 ]] || die "no .stl/.ply/.obj files found in $CASE_FILE"
else
    scan_list=("$CASE_FILE")
fi

work_dir="$(mktemp -d /tmp/tgn_XXXXXX)"
cleanup() {
    local code=$?
    trap - EXIT
    rm -rf -- "$work_dir"
    exit "$code"
}
trap cleanup EXIT

input_root="${work_dir}/input"
json_root="${work_dir}/json"
mkdir -p "$input_root" "$json_root"

echo "[entrypoint] python : $(python -V 2>&1)"
echo "[entrypoint] torch  : $(python -c 'import torch; print(torch.__version__)')"
echo "[entrypoint] cuda   : $(python -c 'import torch; print(torch.cuda.is_available())')"
if python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
    echo "[entrypoint] gpu    : $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
else
    die "no CUDA device: this model needs a GPU"
fi
echo "[entrypoint] model  : $MODEL ($(basename "$MODEL_SCRIPT"))"
echo "[entrypoint] ckpts  : $CKPT_DIR"
echo "[entrypoint] scans  : ${#scan_list[@]}"
echo "[entrypoint] output : $SAVE_PATH"

# --- convert every scan to the expected OBJ layout --------------------------------
flip_args=()
if [[ "$FLIP_Y" == "1" ]]; then flip_args+=(--flip-y); fi
if [[ "$FLIP_ARCH" == "1" ]]; then flip_args+=(--flip-arch); fi

objs=()
for scan in "${scan_list[@]}"; do
    obj="$(python "${SCRIPT_DIR}/prepare_input.py" \
        --input "$scan" --out "$input_root" --up-axis "$UP_AXIS" \
        --jaw "$JAW" ${flip_args[@]+"${flip_args[@]}"} | tail -n 1)"
    [[ -s "$obj" ]] || die "conversion failed for $scan"
    objs+=("$obj")
done

# --- inference (models are loaded once for the whole batch) ----------------------
cd "$TGN_DIR"
echo "[entrypoint] running inference on ${#objs[@]} scan(s)"
python "$MODEL_SCRIPT" \
    --input_path "$input_root" \
    --save_path "$json_root" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

# --- clean up over-segmentation ---------------------------------------------------
echo "[entrypoint] postprocess : join ${JOIN_DISTANCE} mm, drop < ${MIN_PIECE} mm / ${MIN_FACES} faces"
for obj in "${objs[@]}"; do
    stem="$(basename "${obj%.obj}")"
    json="${json_root}/${stem}.json"
    [[ -s "$json" ]] || continue
    python "${SCRIPT_DIR}/postprocess_labels.py" \
        --mesh "$obj" --json "$json" --out "$json" \
        --join-distance "$JOIN_DISTANCE" --min-faces "$MIN_FACES" --min-piece "$MIN_PIECE" \
        || echo "[entrypoint] WARNING: postprocessing failed for $stem, keeping the raw prediction" >&2
done

# --- render results --------------------------------------------------------------
failed=0
for obj in "${objs[@]}"; do
    stem="$(basename "${obj%.obj}")"
    json="${json_root}/${stem}.json"
    if [[ ! -s "$json" ]]; then
        echo "[entrypoint] FAILED: no prediction for $stem" >&2
        failed=$((failed + 1))
        continue
    fi
    cp "$json" "${SAVE_PATH}/${stem}.json"
    split_args=()
    if [[ "$SPLIT" == "1" ]]; then
        split_args=(--split-dir "${SAVE_PATH}/${stem}_teeth")
    fi
    # prepare_input.py records the orientation it applied, so the mask can be
    # written back in the frame of the original scan.
    meta_args=()
    meta="${obj%.obj}.meta.json"
    if [[ -f "$meta" ]]; then meta_args=(--meta "$meta"); fi
    python "${SCRIPT_DIR}/labels_to_mesh.py" \
        --mesh "$obj" --json "$json" \
        --out-ply "${SAVE_PATH}/${stem}_mask.ply" \
        ${meta_args[@]+"${meta_args[@]}"} \
        ${split_args[@]+"${split_args[@]}"} || { failed=$((failed + 1)); continue; }
    echo "[entrypoint] -> ${SAVE_PATH}/${stem}_mask.ply"
done

# --- optional upload -------------------------------------------------------------
if [[ -n "${HF_UPLOAD_REPO:-}" && -n "${HF_TOKEN:-}" ]]; then
    echo "[entrypoint] uploading $SAVE_PATH -> $HF_UPLOAD_REPO"
    upload_prefix="${HF_UPLOAD_PATH:-$(basename "$SAVE_PATH")}"
    while IFS= read -r file; do
        rel="${file#"$SAVE_PATH"/}"
        python "${SCRIPT_DIR}/upload_result.py" \
            --file "$file" --repo_id "$HF_UPLOAD_REPO" \
            --path_in_repo "${upload_prefix}/${rel}" || failed=$((failed + 1))
    done < <(find "$SAVE_PATH" -type f | sort)
fi

if [[ "$failed" -gt 0 ]]; then
    echo "[entrypoint] ERROR: $failed result(s) failed, see the log above" >&2
    exit 1
fi
echo "[entrypoint] done (exit 0)"
