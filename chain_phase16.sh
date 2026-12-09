#!/usr/bin/env bash
# Phase 16 chain: C3 first (pre-registered order), then the base re-run. Each arm's runner pushes as it goes.
cd "$(dirname "$0")"
bash run_phase16.sh C3; rc=$?
echo "[chain] C3 exit $rc"
[ $rc = 0 ] || exit $rc
bash run_phase16.sh base; echo "[chain] base exit $?"
