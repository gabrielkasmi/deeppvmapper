#!/bin/bash
set -uo pipefail

# -------- Config --------
# Every path / setting can be overridden through an environment variable so the
# same script runs unchanged from a git checkout in /workspace (historical
# RunPod layout, the defaults below) or from the Docker image (code in
# /opt/deeppvmapper, data in the mounted /workspace volume, see Dockerfile).
#
#   DEPTS="017:2024 02A:2024"   departments to process (dept:year, space or
#                               comma separated; zero-padded 3 chars, 02A/02B)
#   MAX_TILES=10                test or profiling run: only the first N tiles
#                               of each department
#   PROFILE=1                   write the per-stage timings to
#                               OUTPUT_DIR/timings_{dpt}_{year}.json
#                               (default: 1 when MAX_TILES is set)
#   KEEP_DATA=1                 never delete the downloaded BD ORTHO
#                               (default: 1 when MAX_TILES is set, so repeated
#                               profiling runs reuse the same download)
#   STEPS=3                     step 3 only (characterization + post-processing)
#                               from OUTPUT_DIR/arrays_{d}_{yyyy}.geojson: no image
#                               download, CPU is enough; a department whose
#                               characteristics_{d}_{yyyy}.csv exists is skipped
#                               (default: all steps)
#   REGION=ch                   region profile (regions/{name}.yml or a path; default
#                               the region of CONFIG_FILE, 'fr'); written into CONFIG_FILE
#   BBOX=7.38,46.92,7.48,46.98  bbox (lon/lat) instead of the zone polygon (STAC imagery source)
#   DOWNLOADS_DIR=/workspace/downloads  national datasets downloaded once (swissTLM3D,
#                               LOD2...), kept across zones and runs; written into CONFIG_FILE
#   TEMP_DIR=/root/dpvm-temp    one sub-folder per department and year (TEMP_DIR/D017_2024):
#                               a failed department keeps its own state for
#                               resuming without polluting the next one
#
# Cleanup policy: a department's downloads are deleted ONLY after main.py
# succeeded (main.py itself deletes its temp folder on success). On failure,
# images and temp are kept: rerun with the same DEPTS to resume.
#
# Downloads: the BD ORTHO (pipeline input) and, for the post-processing, the
# OSM car parks of the region (Geofabrik extract, into the department's temp
# folder). BD TOPO buildings and solar farms are queried from the IGN WFS
# during aggregation, and communes are attached downstream.
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
CODE_DIR="${CODE_DIR:-$SCRIPT_DIR}"
WORKSPACE="${WORKSPACE:-/workspace}"

if [ -n "${DEPTS:-}" ]; then
    read -r -a DEPTS_YEARS <<< "${DEPTS//,/ }"
else
    DEPTS_YEARS=(
        "02A:2024"
        "02B:2024"
    )
fi

# The repo's own config.yml (edited in place per department, as before).
CONFIG_FILE="${CONFIG_FILE:-${CODE_DIR}/config.yml}"
IMAGES_BASE="${IMAGES_BASE:-${WORKSPACE}/images}"
LOG_FILE="${LOG_FILE:-${CODE_DIR}/pipeline_log.txt}"
MAX_TILES="${MAX_TILES:-}"
if [ -n "$MAX_TILES" ]; then
    KEEP_DATA="${KEEP_DATA:-1}"
    PROFILE="${PROFILE:-1}"
else
    KEEP_DATA="${KEEP_DATA:-0}"
    PROFILE="${PROFILE:-0}"
fi
FAILED_DOWNLOADS=" "
STEPS="${STEPS:-all}"

# Optional overrides written into CONFIG_FILE (left untouched when unset).
TEMP_DIR="${TEMP_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
REGION="${REGION:-}"
DOWNLOADS_DIR="${DOWNLOADS_DIR:-}"
BBOX="${BBOX:-}"
# Legacy local weights: MODEL_DIR set -> local_model: True + model_dir
# (default: weights loaded from Hugging Face).
MODEL_DIR="${MODEL_DIR:-}"

TILES_JSON="${TILES_JSON:-${SCRIPT_DIR}/tiles_list.json}"
USE_TILES=0

# -------- Arguments --------
for arg in "$@"; do
    case "$arg" in
        --tiles)
            USE_TILES=1
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 1
            ;;
    esac
done

if [ "$USE_TILES" -eq 1 ] && [ ! -f "$TILES_JSON" ]; then
    echo "ERROR: --tiles given but ${TILES_JSON} not found." >&2
    exit 1
fi

PREFETCH_IMG_PID=""

mkdir -p "$IMAGES_BASE" "$(dirname "$LOG_FILE")"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: config not found: ${CONFIG_FILE}" >&2
    exit 1
fi

echo "Pipeline started on $(date)" > $LOG_FILE

# -------- Functions --------

# key in tiles_list.json: "D${dept}" with dept as written in DEPTS_YEARS
# (zero-padded to 3, e.g. "008", "02A") -- consistent with the rest of the
# pipeline, no numeric conversion here, so Corsica needs nothing special
update_tiles_list() {
    local dept=$1
    local key="D${dept}"
    python3 - "$CONFIG_FILE" "$TILES_JSON" "$key" <<'PYEOF'
import sys, json, re
config_file, tiles_json, key = sys.argv[1], sys.argv[2], sys.argv[3]
with open(tiles_json) as f:
    data = json.load(f)
if key not in data:
    print(f"[TILES] WARNING: key {key} missing from {tiles_json}, tiles_list left empty.", file=sys.stderr)
    tiles = []
else:
    tiles = data[key]
lines = ["tiles_list:"]
for t in tiles:
    lines.append(f'  - "{t}"')
new_block = "\n".join(lines)
with open(config_file) as f:
    content = f.read()
pattern = re.compile(r"^tiles_list:.*?(?=^\S|\Z)", re.DOTALL | re.MULTILINE)
if pattern.search(content):
    content = pattern.sub(new_block + "\n", content, count=1)
else:
    content = content.rstrip("\n") + "\n\n" + new_block + "\n"
with open(config_file, "w") as f:
    f.write(content)
print(f"[TILES] {len(tiles)} tiles set for {key}.")
PYEOF
}

# Replaces the whole "key : value" line, whatever the current value (empty in
# the template, quoted or not) -- the previous pattern only matched an already
# quoted value and silently did nothing on a fresh config.yml.
set_config_key() {
    local key=$1
    local value=$2
    # -i.bak + rm: works with both GNU sed (Linux/Docker) and BSD sed (macOS)
    sed -i.bak "s|^${key}[[:space:]]*:.*$|${key} : '${value}'|" "$CONFIG_FILE" && rm -f "${CONFIG_FILE}.bak"
}

update_config() {
    local dept=$1
    local year=$2
    set_config_key source_images_dir "${IMAGES_BASE}/D${dept}_${year}"
    if [ -n "$MODEL_DIR" ]; then
        set_config_key model_dir "$MODEL_DIR"
        sed -i.bak "s|^local_model[[:space:]]*:.*$|local_model  : True|" "$CONFIG_FILE" && rm -f "${CONFIG_FILE}.bak"
    fi
    [ -n "$TEMP_DIR" ]     && set_config_key temp_dir           "${TEMP_DIR}/D${dept}_${year}"
    [ -n "$OUTPUT_DIR" ]   && set_config_key outputs_dir        "$OUTPUT_DIR"
    [ -n "$REGION" ]       && set_config_key region             "$REGION"
    [ -n "$DOWNLOADS_DIR" ] && set_config_key downloads_dir     "$DOWNLOADS_DIR"
    local s12=True
    [ "$STEPS" = "3" ] && s12=False
    # unquoted booleans ('False' quoted would be a truthy string)
    sed -i.bak -e "s|^run_classification[[:space:]]*:.*$|run_classification : ${s12}|" \
               -e "s|^run_segmentation[[:space:]]*:.*$|run_segmentation   : ${s12}|" \
               -e "s|^run_aggregation[[:space:]]*:.*$|run_aggregation    : True|" \
               "$CONFIG_FILE" && rm -f "${CONFIG_FILE}.bak"
    if [ "$USE_TILES" -eq 1 ]; then
        update_tiles_list "$dept"
    fi
}

# Images and temp state are only reused by a run over the same area: a folder
# downloaded for another BBOX (e.g. a small MAX_TILES test), or holding no
# raster (a failed or empty download), is removed and fetched again; a folder
# without stamp is completed when a BBOX is given (the download keeps the
# tiles already there), else kept as is (put there by hand); the temp state of
# a run with another BBOX or MAX_TILES is dropped too (its progress would make
# main.py "resume" a different run).
has_rasters() {
    [ -n "$(find "$1" -maxdepth 2 -type f \( -iname '*.tif' -o -iname '*.tiff' -o -iname '*.jp2' -o -iname '*.vrt' -o -iname '*.img' \) -print -quit 2>/dev/null)" ]
}

reuse_or_reset() {
    local dept=$1 year=$2
    local img="${IMAGES_BASE}/D${dept}_${year}"
    # no stamp: a folder put there by hand, kept as is
    if [ -d "$img" ] && { ! has_rasters "$img" || { [ -f "$img/.bbox" ] && [ "$(cat "$img/.bbox")" != "${BBOX}" ]; }; }; then
        echo "[PREFETCH] D${dept}_${year}: no raster, or images of another BBOX: downloaded again."
        rm -rf "$img"
    fi
    if [ -n "$TEMP_DIR" ] && [ -d "${TEMP_DIR}/D${dept}_${year}" ] \
        && [ "$(cat "${TEMP_DIR}/D${dept}_${year}/.run" 2>/dev/null)" != "bbox=${BBOX} max_tiles=${MAX_TILES}" ]; then
        echo "[PREFETCH] D${dept}_${year}: temp state of another run (BBOX / MAX_TILES), dropped."
        rm -rf "${TEMP_DIR}/D${dept}_${year}"
    fi
}

download_next() {
    local dept=$1
    local year=$2

    [ "$STEPS" = "3" ] || reuse_or_reset "$dept" "$year"
    if [ "$STEPS" = "3" ]; then
        PREFETCH_IMG_PID=""
    elif [ -f "${IMAGES_BASE}/D${dept}_${year}/.bbox" ] || { [ -d "${IMAGES_BASE}/D${dept}_${year}" ] && [ -z "$BBOX" ]; }; then
        echo "[PREFETCH] Images D${dept}_${year} already on disk, skipped."
        PREFETCH_IMG_PID=""
    else
        echo "[PREFETCH] Images D${dept}_${year}..."
        (cd "$IMAGES_BASE" && python "${CODE_DIR}/download_images.py" $dept $year \
            ${REGION:+--region "$REGION"} ${BBOX:+--bbox="$BBOX"} ${DOWNLOADS_DIR:+--downloads-dir "$DOWNLOADS_DIR"}) \
            > /tmp/prefetch_img_${dept}.log 2>&1 &
        PREFETCH_IMG_PID=$!
    fi
    # OSM car parks (post-processing), into the department's temp folder;
    # best effort: the aggregation downloads them itself if this failed.
    # Only with TEMP_DIR (one temp folder per department): the shared default
    # temp folder is deleted when the current department succeeds.
    if [ -n "$TEMP_DIR" ]; then
        (python "${CODE_DIR}/scripts/src/osm.py" "$dept" --cache "${TEMP_DIR}/D${dept}_${year}/osm" \
            ${REGION:+--region "$REGION"} ${DOWNLOADS_DIR:+--downloads-dir "$DOWNLOADS_DIR"}) \
            > /tmp/prefetch_osm_${dept}.log 2>&1 &
    fi
}

# A failed download leaves a partial folder behind, which the "already on
# disk" check of download_next would then take for a complete one on the next
# run: it is removed, and the department is flagged so main.py is not started
# on incomplete data.
wait_prefetch() {
    local dept=$1
    local year=$2
    if [ -n "$PREFETCH_IMG_PID" ]; then
        echo "[PREFETCH] Waiting for the D${dept} image download..."
        # progress: last line of the download log every PROGRESS_EVERY s
        # (file in progress, %, speed, ETA)
        local log="/tmp/prefetch_img_${dept}.log" last="" line
        while kill -0 "$PREFETCH_IMG_PID" 2>/dev/null; do
            line=$(tr '\r' '\n' < "$log" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -n 1)
            if [ -n "$line" ] && [ "$line" != "$last" ]; then
                echo "[PREFETCH] D${dept}: ${line}"
                last="$line"
            fi
            sleep "${PROGRESS_EVERY:-30}"
        done
        if wait $PREFETCH_IMG_PID && has_rasters "${IMAGES_BASE}/D${dept}_${year}"; then
            echo "[PREFETCH] Images D${dept} OK"
            printf '%s' "${BBOX}" > "${IMAGES_BASE}/D${dept}_${year}/.bbox"
        else
            echo "[PREFETCH] ERROR images D${dept} - see /tmp/prefetch_img_${dept}.log"
            echo "FAIL D${dept} - image download error - $(date)" >> $LOG_FILE
            rm -rf "${IMAGES_BASE}/D${dept}_${year}"
            FAILED_DOWNLOADS="${FAILED_DOWNLOADS}${dept} "
        fi
        PREFETCH_IMG_PID=""
    fi
}

download_failed() {
    [[ "$FAILED_DOWNLOADS" == *" $1 "* ]]
}

cleanup() {
    local dept=$1
    local year=$2
    echo "[CLEANUP] Deleting the D${dept} images..."
    rm -rf "${IMAGES_BASE}/D${dept}_${year}" || true
}

remaining_downloads() {
    echo "[KEEP] D${1} images kept: ${IMAGES_BASE}/D${1}_${2}"
}

# -------- Pipeline --------
# The loop only prefetches the NEXT department: fetch the first one up front
# (no-op when already on disk, e.g. downloaded by hand as before).
FIRST_PAIR=${DEPTS_YEARS[0]}
download_next "${FIRST_PAIR%%:*}" "${FIRST_PAIR##*:}"
wait_prefetch "${FIRST_PAIR%%:*}" "${FIRST_PAIR##*:}"

for i in "${!DEPTS_YEARS[@]}"; do
    PAIR=${DEPTS_YEARS[$i]}
    DEPT=${PAIR%%:*}
    YEAR=${PAIR##*:}

    NEXT_PAIR=${DEPTS_YEARS[$((i+1))]:-""}
    NEXT_DEPT=${NEXT_PAIR%%:*}
    NEXT_YEAR=${NEXT_PAIR##*:}

    echo "==============================="
    echo "[RUN] D${DEPT}_${YEAR}"
    echo "==============================="

    update_config $DEPT $YEAR

    if [ -n "$NEXT_DEPT" ]; then
        download_next $NEXT_DEPT $NEXT_YEAR
    fi

    D_TAG="$(echo "$DEPT" | sed 's/^0*//')_${YEAR}"
    OUT="$(sed -n "s|^outputs_dir[[:space:]]*:[[:space:]]*'\{0,1\}\([^']*\)'\{0,1\}[[:space:]]*$|\1|p" "$CONFIG_FILE")"
    case "$OUT" in /*) ;; *) OUT="${CODE_DIR}/${OUT}" ;; esac
    if [ "$STEPS" = "3" ] && [ -f "${OUT}/characteristics_${D_TAG}.csv" ]; then
        echo "[SKIP] D${DEPT}_${YEAR} already characterized."
        echo "SKIP D${DEPT}_${YEAR} - already done - $(date)" >> $LOG_FILE
    elif [ "$STEPS" = "3" ] && [ ! -f "${OUT}/arrays_${D_TAG}.geojson" ]; then
        echo "[SKIP] ${OUT}/arrays_${D_TAG}.geojson not found."
        echo "FAIL D${DEPT}_${YEAR} - arrays not found - $(date)" >> $LOG_FILE
    elif download_failed "$DEPT" || { [ "$STEPS" != "3" ] && ! has_rasters "${IMAGES_BASE}/D${DEPT}_${YEAR}"; }; then
        echo "[SKIP] D${DEPT} download incomplete - main.py not started."
        echo "FAIL D${DEPT}_${YEAR} - not started (incomplete download) - $(date)" >> $LOG_FILE
    else
        cd "$CODE_DIR"
        if [ -n "$TEMP_DIR" ]; then
            mkdir -p "${TEMP_DIR}/D${DEPT}_${YEAR}"
            printf '%s' "bbox=${BBOX} max_tiles=${MAX_TILES}" > "${TEMP_DIR}/D${DEPT}_${YEAR}/.run"
        fi
        # passed as a plain string -- main.py normalizes zero-padding itself and
        # handles Corsica ("02A"/"02B") directly; no more base-10 bash arithmetic
        # (which broke on values like "02A": "value too great for base")
        if python main.py --dpt "$DEPT" --year "$YEAR" --config "$CONFIG_FILE" ${MAX_TILES:+--max-tiles "$MAX_TILES"} $([ "$PROFILE" = "1" ] && echo --profile); then
            echo "[DONE] D${DEPT} finished."
            echo "OK   D${DEPT}_${YEAR} - $(date)" >> $LOG_FILE
            if [ "$STEPS" = "3" ]; then
                :
            elif [ "$KEEP_DATA" = "1" ]; then
                remaining_downloads "$DEPT" "$YEAR"
            else
                cleanup $DEPT $YEAR
            fi
        else
            echo "[ERROR] main.py failed on D${DEPT} - images and temp kept for resuming, moving on to the next department."
            echo "FAIL D${DEPT}_${YEAR} - main.py error (data kept, rerun to resume) - $(date)" >> $LOG_FILE
            remaining_downloads "$DEPT" "$YEAR"
        fi
    fi

    wait_prefetch "$NEXT_DEPT" "$NEXT_YEAR"

done

echo "========================"
echo "Pipeline complete."
echo "========================"
echo "Pipeline finished on $(date)" >> $LOG_FILE