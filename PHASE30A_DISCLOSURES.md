# Phase 30a disclosures

Changes and findings after PHASE30A_AMENDMENTS.md was pushed (b161a57).

1. **No rule or code changes.** Every stage from `sources` to `end` ran on the pushed amendment code with no traceback and no fix. No threshold, seed, strength grid or exclusion rule was changed.
2. **Pod stopped at the end (departs from spec §11).** The spec says to leave the pod running. After the run began, the user told me to "stop the pod once everything is done". The user's later instruction takes precedence. I stop the pod only after the phase30a branch is pushed and verified on the remote and /workspace/phase30a_backup/phase30a.bundle verifies. Stopping wipes the pod's root filesystem, including this checkout; everything is pushed or kept in /workspace.
3. **Bundle rebuilt.** This file was added after the `end` stage, so the bundle was rebuilt (`^ef9a2f7 phase30a`) and verified again to contain it.
