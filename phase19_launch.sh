#!/usr/bin/env bash
# Launch the Phase 19 pre-screen after the Phase 18 chain exits (the Phase 18 chain is not edited).
#   setsid bash phase19_launch.sh <phase18_chain_pid> > /workspace/phase19_launch.log 2>&1 < /dev/null &
# Waits for that PID to exit, removes the runpodctl stop-suppression wrapper (user decision 2026-12-11: the pod stops
# at the end of Phase 19, per spec section 7), then runs chain_phase19.sh under its OWN 10h timeout.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P18=${1:?phase 18 chain pid}
WS=${PHASE19_WS:-/workspace}
echo "[launch] $(date -Is) waiting for the Phase 18 chain (pid $P18) to exit"
while kill -0 "$P18" 2>/dev/null; do sleep 30; done
echo "[launch] $(date -Is) Phase 18 chain exited; last lines of its log:"
tail -5 "$WS/phase18_chain.log" 2>/dev/null
if [ -z "${PHASE19_WS:-}" ] && grep -q "runpodctl shadow" /usr/local/bin/runpodctl 2>/dev/null; then
  rm -f /usr/local/bin/runpodctl && echo "[launch] removed the runpodctl stop-suppression wrapper"
fi
echo "[launch] $(date -Is) starting chain_phase19.sh under timeout 10h; log $WS/phase19_chain.log"
exec timeout --signal=TERM --kill-after=600 10h bash "$REPO/chain_phase19.sh" >> "$WS/phase19_chain.log" 2>&1 < /dev/null
