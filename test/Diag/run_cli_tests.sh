#!/bin/sh
# Smoke tests of the oxDNA_diag command line on the reference data: every task runs, writes JSON and returns the expected
# verdicts (a stuck/wrong input must be reported as such).  Usage: run_cli_tests.sh path/to/oxDNA_diag
BIN=$1
REF=$(cd "$(dirname "$0")" && pwd)/reference
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail=0
check() { # description, file, pattern that must appear
	if grep -q "$3" "$2"; then echo "ok   $1"; else echo "FAIL $1 (no '$3' in $2)"; fail=1; fi
}

"$BIN" task=selftest output="$TMP/self.json" || { echo "FAIL selftest exit status"; fail=1; }
check "selftest has no failures" "$TMP/self.json" '"failures": 0'

"$BIN" task=timeseries series_files="$REF/series_transient.txt" column=1 output="$TMP/ts.json"
check "timeseries tau" "$TMP/ts.json" '"tau_int"'
check "timeseries finds a burn-in" "$TMP/ts.json" '"t0_chodera"'

"$BIN" task=timeseries series_files="$REF/chain0.txt,$REF/chain1.txt,$REF/chain2.txt" column=0 output="$TMP/rh.json"
check "split R-hat reported" "$TMP/rh.json" '"split_rhat"'

"$BIN" task=markov dtraj_files="$REF/dtraj_cycle.txt" output="$TMP/mk.json"
check "driven cycle violates detailed balance" "$TMP/mk.json" '"violated": true'
"$BIN" task=markov dtraj_files="$REF/dtraj_lumped.txt" output="$TMP/mk2.json"
check "lumped chain fails Chapman-Kolmogorov" "$TMP/mk2.json" '"passed": false'

"$BIN" task=committor shots_file="$REF/shots_bad.txt" output="$TMP/cm.json"
check "two-basin committor is not adequate" "$TMP/cm.json" '"adequate": false'

"$BIN" task=toy_exchange toy_prefix="$TMP/good" toy_blocks=1500 toy_seed=7 output="$TMP/gen.json"
"$BIN" "$TMP/good.in" output="$TMP/good.json" 2>"$TMP/good.txt"
check "umbrella task writes gates" "$TMP/good.json" '"E8"'
if grep -q 'swap-rule check failed' "$TMP/good.txt"; then echo "FAIL correct swap rule flagged"; fail=1; else echo "ok   correct swap rule is not flagged"; fi
"$BIN" task=toy_exchange toy_prefix="$TMP/bad" toy_blocks=1500 toy_seed=7 toy_rule=sign_flip output="$TMP/gen2.json"
"$BIN" "$TMP/bad.in" output="$TMP/bad.json" 2>"$TMP/bad.txt"
check "wrong swap rule fails E8" "$TMP/bad.txt" 'E8 FAIL.*swap-rule check failed'

# a bad input is an error with a non-zero exit status and a message, not a crash
if "$BIN" task=nonsense >/dev/null 2>"$TMP/err.txt"; then echo "FAIL unknown task accepted"; fail=1; else check "unknown task is an error" "$TMP/err.txt" 'unknown task'; fi
exit $fail
