#!/bin/bash
# Container entrypoint.
#   docker run ... <cmd>          -> runs <cmd> (e.g. bash, python main.py ...)
#   ZONES set, no command         -> runs the full pipeline (run.py)
#   otherwise                     -> stays idle, so a RunPod pod remains up and
#                                    you can connect over SSH and run run.py by hand
#
# SSH: when PUBLIC_KEY is set (RunPod injects the account's SSH keys there),
# sshd is started with that key for root (key auth only, no password).
set -e

# Shell sessions (our sshd, or RunPod's own SSH proxy / web terminal) do not
# inherit the container environment: export it for every login shell
# (PATH with the venv, CODE_DIR, OUTPUT_DIR, RunPod variables...).
export -p | grep -v -E '^declare -x (PUBLIC_KEY|HOME|HOSTNAME|PWD|OLDPWD|SHLVL|TERM|_)(=|$)' \
    > /etc/profile.d/dpvm-env.sh
echo 'cd /opt/deeppvmapper' >> /etc/profile.d/dpvm-env.sh
grep -q dpvm-env /root/.bashrc 2>/dev/null || echo '. /etc/profile.d/dpvm-env.sh' >> /root/.bashrc

if [ -n "${PUBLIC_KEY:-}" ]; then
    mkdir -p /root/.ssh /run/sshd
    echo "$PUBLIC_KEY" > /root/.ssh/authorized_keys
    chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys
    ssh-keygen -A >/dev/null
    /usr/sbin/sshd
    echo "[ssh] sshd started"
fi

if [ "$#" -gt 0 ]; then
    exec "$@"
fi

# ZONES is the generic name; DEPTS is kept as a legacy alias.
if [ -z "${ZONES:-}" ] && [ -n "${DEPTS:-}" ]; then
    export ZONES="$DEPTS"
fi

if [ -n "${ZONES:-}" ]; then
    cd /opt/deeppvmapper && exec python3 run.py
fi

[ -z "${PUBLIC_KEY:-}" ] && echo "[ssh] PUBLIC_KEY not set: sshd not started (set it in the pod template)"
echo "DeepPVMapper image ready. Set ZONES (e.g. ZONES=\"090:2026\") or, over SSH:"
echo "  tmux new -s dpvm"
echo "  ZONES=\"090:2026\" MAX_TILES=10 python3 run.py"
exec sleep infinity
