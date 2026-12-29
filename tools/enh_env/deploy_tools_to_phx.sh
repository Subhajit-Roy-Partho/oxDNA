#!/bin/bash
# Run LOCALLY: copies tools/enh_env/*.sh to phx:/scratch/$USER/oxdna_enh/{tools,scripts} (file copy only).
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
PSSH="${PSSH:-ssh}"
tar -C "$D" -cf - --exclude=README.md . | "$PSSH" phx 'mkdir -p /scratch/$USER/oxdna_enh/tools /scratch/$USER/oxdna_enh/logs && cd /scratch/$USER/oxdna_enh/tools && tar -xf - && chmod +x *.sh'
echo "deployed to phx:/scratch/$USER/oxdna_enh/tools"
