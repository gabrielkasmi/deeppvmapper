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
#   MAX_TILES=10                profiling run: only the first N tiles of each
#                               department (timings in OUTPUT_DIR/timings_*.json)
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

TOPO_YEAR="${TOPO_YEAR:-2026}"
TOPO_DATE="${TOPO_DATE:-2026-03-15}"
CONFIG_FILE="${CONFIG_FILE:-${WORKSPACE}/deeppvmapper/config.yml}"
IMAGES_BASE="${IMAGES_BASE:-${WORKSPACE}/images}"
TOPO_BASE="${TOPO_BASE:-${WORKSPACE}/topo}"
LOG_FILE="${LOG_FILE:-${WORKSPACE}/deeppvmapper/pipeline_log.txt}"
MAX_TILES="${MAX_TILES:-}"

# Optional overrides written into CONFIG_FILE (left untouched when unset).
MODEL_DIR="${MODEL_DIR:-}"
COMMUNES_DIR="${COMMUNES_DIR:-}"
TEMP_DIR="${TEMP_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

TILES_JSON="${TILES_JSON:-${SCRIPT_DIR}/tiles_list.json}"
USE_TILES=0

# -------- Arguments --------
for arg in "$@"; do
    case "$arg" in
        --tiles)
            USE_TILES=1
            ;;
        *)
            echo "Argument inconnu: $arg" >&2
            exit 1
            ;;
    esac
done

if [ "$USE_TILES" -eq 1 ] && [ ! -f "$TILES_JSON" ]; then
    echo "ERREUR: --tiles demande mais ${TILES_JSON} introuvable." >&2
    exit 1
fi

PREFETCH_IMG_PID=""
PREFETCH_TOPO_PID=""

mkdir -p "$IMAGES_BASE" "$TOPO_BASE" "$(dirname "$LOG_FILE")" "$(dirname "$CONFIG_FILE")"

# The config is edited in place below (per-department paths), so it must live
# in a writable location: seed it from the template shipped with the code.
if [ ! -f "$CONFIG_FILE" ]; then
    cp "${CODE_DIR}/config.yml" "$CONFIG_FILE"
    echo "[CONFIG] ${CONFIG_FILE} cree depuis ${CODE_DIR}/config.yml"
fi

echo "Pipeline demarre le $(date)" > $LOG_FILE

# -------- Fonctions --------

# cle du json tiles_list.json : "D${dept}" avec dept tel qu'ecrit dans
# DEPTS_YEARS (zero-pad-3, ex "008", "02A") -- coherent avec le reste du
# pipeline, aucune conversion numerique ici, donc rien a adapter pour la Corse
update_tiles_list() {
    local dept=$1
    local key="D${dept}"
    python3 - "$CONFIG_FILE" "$TILES_JSON" "$key" <<'PYEOF'
import sys, json, re
config_file, tiles_json, key = sys.argv[1], sys.argv[2], sys.argv[3]
with open(tiles_json) as f:
    data = json.load(f)
if key not in data:
    print(f"[TILES] ATTENTION: cle {key} absente de {tiles_json}, tiles_list laisse vide.", file=sys.stderr)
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
print(f"[TILES] {len(tiles)} tuiles injectees pour {key}.")
PYEOF
}

# Replaces the whole "key : value" line, whatever the current value (empty in
# the template, quoted or not) -- the previous pattern only matched an already
# quoted value and silently did nothing on a fresh config.yml.
set_config_key() {
    local key=$1
    local value=$2
    sed -i "s|^${key}[[:space:]]*:.*$|${key} : '${value}'|" "$CONFIG_FILE"
}

update_config() {
    local dept=$1
    local year=$2
    set_config_key source_images_dir "${IMAGES_BASE}/D${dept}_${year}"
    set_config_key source_topo_dir   "${TOPO_BASE}/D${dept}_${TOPO_YEAR}"
    [ -n "$MODEL_DIR" ]    && set_config_key model_dir          "$MODEL_DIR"
    [ -n "$COMMUNES_DIR" ] && set_config_key source_commune_dir "$COMMUNES_DIR"
    [ -n "$TEMP_DIR" ]     && set_config_key temp_dir           "$TEMP_DIR"
    [ -n "$OUTPUT_DIR" ]   && set_config_key outputs_dir        "$OUTPUT_DIR"
    if [ "$USE_TILES" -eq 1 ]; then
        update_tiles_list "$dept"
    fi
}

download_next() {
    local dept=$1
    local year=$2

    if [ -d "${IMAGES_BASE}/D${dept}_${year}" ]; then
        echo "[PREFETCH] Images D${dept}_${year} deja presentes, skip."
        PREFETCH_IMG_PID=""
    else
        echo "[PREFETCH] Images D${dept}_${year}..."
        (cd "$IMAGES_BASE" && python "${CODE_DIR}/download_images.py" $dept $year) > /tmp/prefetch_img_${dept}.log 2>&1 &
        PREFETCH_IMG_PID=$!
    fi

    if [ -d "${TOPO_BASE}/D${dept}_${TOPO_YEAR}" ]; then
        echo "[PREFETCH] Topo D${dept} deja presente, skip."
        PREFETCH_TOPO_PID=""
    else
        echo "[PREFETCH] Topo D${dept}..."
        (cd "$TOPO_BASE" && python "${CODE_DIR}/download_topo.py" $dept $TOPO_YEAR $TOPO_DATE) > /tmp/prefetch_topo_${dept}.log 2>&1 &
        PREFETCH_TOPO_PID=$!
    fi
}

wait_prefetch() {
    local dept=$1
    # images and topo are waited independently: either one may have been
    # skipped (already on disk) while the other is still downloading.
    if [ -n "$PREFETCH_IMG_PID" ]; then
        echo "[PREFETCH] Attente fin telechargement images D${dept}..."
        wait $PREFETCH_IMG_PID && echo "[PREFETCH] Images D${dept} OK" || { echo "[PREFETCH] ERREUR images D${dept} - voir /tmp/prefetch_img_${dept}.log"; echo "FAIL D${dept} - download images erreur - $(date)" >> $LOG_FILE; }
        PREFETCH_IMG_PID=""
    fi
    if [ -n "$PREFETCH_TOPO_PID" ]; then
        echo "[PREFETCH] Attente fin telechargement topo D${dept}..."
        wait $PREFETCH_TOPO_PID && echo "[PREFETCH] Topo D${dept} OK" || { echo "[PREFETCH] ERREUR topo D${dept} - voir /tmp/prefetch_topo_${dept}.log"; echo "FAIL D${dept} - download topo erreur - $(date)" >> $LOG_FILE; }
        PREFETCH_TOPO_PID=""
    fi
}

cleanup() {
    local dept=$1
    local year=$2
    echo "[CLEANUP] Suppression D${dept}..."
    rm -rf "${IMAGES_BASE}/D${dept}_${year}" || true
    rm -rf "${TOPO_BASE}/D${dept}_${TOPO_YEAR}" || true
}

# -------- Pipeline --------
# The loop only prefetches the NEXT department: fetch the first one up front
# (no-op when already on disk, e.g. downloaded by hand as before).
FIRST_PAIR=${DEPTS_YEARS[0]}
download_next "${FIRST_PAIR%%:*}" "${FIRST_PAIR##*:}"
wait_prefetch "${FIRST_PAIR%%:*}"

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

    cd "$CODE_DIR"
    # passed as a plain string -- main.py normalizes zero-padding itself and
    # handles Corsica ("02A"/"02B") directly; no more base-10 bash arithmetic
    # (which broke on values like "02A": "value too great for base")
    if python main.py --dpt "$DEPT" --config "$CONFIG_FILE" ${MAX_TILES:+--max-tiles "$MAX_TILES"}; then
        echo "[DONE] D${DEPT} termine."
        echo "OK   D${DEPT}_${YEAR} - $(date)" >> $LOG_FILE
    else
        echo "[ERREUR] main.py a echoue sur D${DEPT} - passage au suivant."
        echo "FAIL D${DEPT}_${YEAR} - main.py erreur - $(date)" >> $LOG_FILE
    fi

    wait_prefetch $NEXT_DEPT

    cleanup $DEPT $YEAR

done

echo "========================"
echo "Pipeline complet."
echo "========================"
echo "Pipeline termine le $(date)" >> $LOG_FILE