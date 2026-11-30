#!/bin/bash
# Container entrypoint.
#   docker run ... <cmd>          -> runs <cmd> (e.g. bash, python main.py ...)
#   DEPTS set, no command         -> runs the full pipeline (run.sh)
#   otherwise                     -> stays idle, so a RunPod pod remains up and
#                                    you can connect over SSH and run run.sh by hand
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

if [ -n "${DEPTS:-}" ]; then
    exec /opt/deeppvmapper/run.sh
fi

[ -z "${PUBLIC_KEY:-}" ] && echo "[ssh] PUBLIC_KEY not set: sshd not started (set it in the pod template)"
echo "DeepPVMapper image ready. Set DEPTS (e.g. DEPTS=\"090:2026\") or, over SSH:"
echo "  tmux new -s dpvm"
echo "  DEPTS=\"090:2026\" MAX_TILES=10 /opt/deeppvmapper/run.sh"
exec sleep infinity
