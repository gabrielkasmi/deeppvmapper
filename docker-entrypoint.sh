#!/bin/bash
# Container entrypoint.
#   docker run ... <cmd>          -> runs <cmd> (e.g. bash, python main.py ...)
#   DEPTS set, no command         -> runs the full pipeline (run.sh)
#   otherwise                     -> stays idle, so a RunPod pod remains up and
#                                    you can open a terminal and run run.sh by hand
set -e

if [ "$#" -gt 0 ]; then
    exec "$@"
fi

if [ -n "${DEPTS:-}" ]; then
    exec /opt/deeppvmapper/run.sh
fi

echo "DeepPVMapper image ready. Set DEPTS (e.g. DEPTS=\"017:2024\") or run:"
echo "  DEPTS=\"017:2024\" MAX_TILES=10 /opt/deeppvmapper/run.sh"
exec sleep infinity
