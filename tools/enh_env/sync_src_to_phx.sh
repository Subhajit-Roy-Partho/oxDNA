#!/bin/bash
# Run on the LOCAL machine. Copies the oxDNA source at a given commit (default master f36f1f3a) to phx scratch.
# Uses `git archive` (read-only on the clone) piped through ssh+tar: a file copy, no computation on the login node
# beyond tar extraction. Source dir on phx: $ENH_ROOT/src/oxDNA  (COMMIT file records the commit).
set -euo pipefail
COMMIT="${1:-f36f1f3a}"
REPO="${OXDNA_REPO:-<OXDNA_CLONE>}"
PSSH="${PSSH:-ssh}"
FULL=$(git -C "$REPO" rev-parse "$COMMIT")
git -C "$REPO" archive --format=tar "$FULL" | "$PSSH" phx "mkdir -p /scratch/$USER/oxdna_enh/src/oxDNA && cd /scratch/$USER/oxdna_enh/src/oxDNA && tar -xf - && echo $FULL > COMMIT"
echo "synced $FULL to phx:/scratch/$USER/oxdna_enh/src/oxDNA"
