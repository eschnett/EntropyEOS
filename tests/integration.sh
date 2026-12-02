#!/usr/bin/env bash
# tests/integration.sh -- end-to-end integration tests for the M1 tools
# (tools/eos_repair, tools/eos_test) over the entropy_eos library.
#
# Run from the repository root (paths below are relative to the CWD);
# `make integration` does this after building the tools. Part A (synthetic)
# is table-free and always runs, including in CI. Its second half (steps
# 8-11 below) drives --synthetic-dirty, a fixed deterministic defect preset
# (entropy_eos/host/synthetic.hpp's dirty_synthetic_options()) that mirrors
# pathologies actually found in the real LS220/SRO stellarcollapse tables --
# a handful of non-finite cs2/gamma points, a clustered non-monotone-T
# entropy patch, a near-flat logenergy plateau, slightly negative cold-corner
# entropies, (M3f) a stiffened high-density corner whose constructed U is
# superluminal, and (1.2.0) a rho-column stitching seam at high T like the
# Hempel DD2/SFHo tables' -- so CI (which has no tables/*.h5) still exercises
# eos_test/eos_repair against them. Part B exercises the four real
# stellarcollapse-format tables under tables/*.h5 (LS220, SRO, DD2, SFHo)
# when present on this machine, and is skipped gracefully (not failed) when
# they are absent.

set -euo pipefail

REPAIR=./tools/eos_repair
TEST=./tools/eos_test

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT

# expect_exit N cmd... -- runs cmd..., compares its exit code against N,
# prints PASS/FAIL, and fails the whole script (exit 1) on a mismatch.
expect_exit() {
  local expected="$1"
  shift
  local actual=0
  set +e
  "$@"
  actual=$?
  set -e
  if [ "$actual" -eq "$expected" ]; then
    echo "PASS (exit $actual): $*"
  else
    echo "FAIL (expected exit $expected, got $actual): $*"
    exit 1
  fi
}

echo "=== Part A: synthetic (table-free, CI-safe) ==="

# 0: every tool answers --version with exit 0 (CODE.md "Versioning"), which is
# also the cheapest possible check that these binaries are the ones just built.
expect_exit 0 "$TEST" --version
expect_exit 0 "$REPAIR" --version

# 1-6: --synthetic-seeded (four seeded monotonicity violations) round trip.
expect_exit 0 "$TEST" --synthetic
expect_exit 1 "$TEST" --synthetic-seeded --write-synthetic "$T/seeded.h5"
expect_exit 1 "$REPAIR" --check-only "$T/seeded.h5"
expect_exit 1 "$REPAIR" "$T/seeded.h5" "$T/repaired.h5" --log "$T/repair.log"
expect_exit 0 "$TEST" "$T/repaired.h5"                     # clean after repair
expect_exit 0 "$REPAIR" --check-only "$T/repaired.h5"      # idempotent through files

# 6b (M3j): the same idempotence check through the WRITE path -- the one that
# used to break. Re-repairing an eos_repair output finds nothing to change, so
# it writes a byte-faithful copy (which inherits the input's own "/repair"
# group through write_stellarcollapse()'s passthrough) and appends no group of
# its own: exit 0. Before M3j this run died with exit 2 ("already has a
# '/repair' group") *after* writing the output, i.e. it reported a perfectly
# clean table as a fatal structural problem.
set +e
"$REPAIR" "$T/repaired.h5" "$T/rerepaired.h5" >"$T/rerepair.out"
rerepair_exit=$?
set -e
if [ "$rerepair_exit" -eq 0 ] && grep -q "no new provenance group" "$T/rerepair.out"; then
  echo "PASS: re-repairing a repaired table exits 0 and appends no provenance group"
else
  echo "FAIL: re-repair of a repaired table exited $rerepair_exit (expected 0), output:"
  cat "$T/rerepair.out"
  exit 1
fi

# 6c (M3j): the group layout that goes with it -- exactly one repair group,
# the inherited one. Best-effort: h5ls ships with HDF5 but is not guaranteed
# to be installed (CI's libhdf5-dev may omit the tools package), and the
# invariant itself is unit-tested in tests/test_io_stellarcollapse.cpp; this
# is the end-to-end confirmation when the tool happens to be there.
if command -v h5ls >/dev/null 2>&1; then
  n_groups=$(h5ls "$T/rerepaired.h5" | grep -cE '^repair(_[0-9]+)?[[:space:]]+Group' || true)
  if [ "$n_groups" -eq 1 ]; then
    echo "PASS: re-repaired output carries exactly one (inherited) repair group"
  else
    echo "FAIL: re-repaired output has $n_groups repair groups (expected 1):"
    h5ls "$T/rerepaired.h5"
    exit 1
  fi
else
  echo "skipped: repair-group layout check (h5ls not installed)"
fi

# 7:
if grep -q "logenergy" "$T/repair.log"; then
  echo "PASS: repair.log mentions a repaired field (logenergy)"
else
  echo "FAIL: repair.log does not mention 'logenergy'"
  exit 1
fi

# 8-11: --synthetic-dirty (LS220/SRO-mimicking defect preset) round trip.
# Unlike the seeded case above, repair cannot make this table fully clean by
# design: "entropy_negative" (the offset cold corner) and "nonfinite_cs2"/
# "nonfinite_gamma" (the planted Inf/NaN) are untouched by repair_table(),
# which only ever acts on "entropy"/"logenergy" monotonicity -- so eos_test
# on the repaired table is expected to still exit 1, and its CSV dump is
# used below to confirm exactly which classes persist.
expect_exit 1 "$TEST" --synthetic-dirty --write-synthetic "$T/dirty.h5"
expect_exit 1 "$REPAIR" "$T/dirty.h5" "$T/dirty_rep.h5" --log "$T/dirty_repair.log"
# M2d-1: unlike the base PAVA/strictify + per-column spline-safe stages
# (both proven idempotent), a *second* eos_repair --check-only here is not
# exit 0: dirty_synthetic_options()'s "entropy" WiggleDefect (a +-0.5
# kB/baryon oscillation over a 6-rho x 3-Ye column block) is a genuinely
# hard block-edge cross-column discontinuity for the tensor-product
# spline-safe-3d stage -- empirically, it reduces that field's (4,4,4)
# violation count substantially but does not reach a fixed point within
# RepairOptions's default round budget (see entropy_eos/host/repair.cpp's
# spline_safe_3d_field() doc comment and tests/test_repair.cpp's dedicated
# tests for the full empirical detail: more rounds do not help -- confirmed
# stable even at 200 rounds -- and a larger diffuse_window/diffuse_alpha
# make it *worse*, not better, so bounding the effort and reporting/
# repairing whatever it finds each run, rather than claiming a single-run
# fixed point, is the correct behavior here, not a bug).
expect_exit 1 "$REPAIR" --check-only "$T/dirty_rep.h5"
expect_exit 1 "$TEST" "$T/dirty_rep.h5" --csv "$T/dirty_rep"

# 11a (M3j): and so this preset is also the CI-safe exercise of the *numbered*
# provenance group. Chaining a second repair onto dirty_rep.h5 does change
# something (see the comment above -- measured: 265 entropy values), and its
# output already carries the first run's "/repair", so the second run records
# itself as "/repair_2" rather than colliding with it. Each group keeps its
# own input_fnv1a, so the chain stays auditable file by file.
set +e
"$REPAIR" "$T/dirty_rep.h5" "$T/dirty_rep2.h5" >"$T/dirty_rerepair.out"
dirty_rerepair_exit=$?
set -e
if [ "$dirty_rerepair_exit" -eq 1 ] && grep -q "provenance group '/repair_2'" "$T/dirty_rerepair.out"; then
  echo "PASS: chaining a repair onto an already-repaired table appends '/repair_2' (exit 1)"
else
  echo "FAIL: chained repair exited $dirty_rerepair_exit (expected 1) or did not write '/repair_2':"
  cat "$T/dirty_rerepair.out"
  exit 1
fi
if command -v h5ls >/dev/null 2>&1; then
  n_groups=$(h5ls "$T/dirty_rep2.h5" | grep -cE '^repair(_[0-9]+)?[[:space:]]+Group' || true)
  if [ "$n_groups" -eq 2 ]; then
    echo "PASS: chained output carries two repair groups (inherited + appended)"
  else
    echo "FAIL: chained output has $n_groups repair groups (expected 2):"
    h5ls "$T/dirty_rep2.h5"
    exit 1
  fi
fi

if [ -f "$T/dirty_rep_entropy_nonmonotone_T.csv" ] || [ -f "$T/dirty_rep_logenergy_nonmonotone_T.csv" ]; then
  echo "FAIL: repaired dirty table still shows entropy/logenergy nonmonotone-T violations"
  exit 1
fi
echo "PASS: repaired dirty table has zero entropy/logenergy nonmonotone-T violations"

if [ -f "$T/dirty_rep_entropy_negative.csv" ] && [ -f "$T/dirty_rep_nonfinite_cs2.csv" ]; then
  echo "PASS: repaired dirty table still reports entropy_negative and nonfinite_cs2, as designed" \
    "(repair_table() never touches either)"
else
  echo "FAIL: expected dirty_rep_entropy_negative.csv and dirty_rep_nonfinite_cs2.csv to exist"
  exit 1
fi

# 11b (M3f): the causal-cap stage's own narrative on the dirty preset. The
# preset plants a smooth rho^2 energy excess that makes the *constructed* U
# superluminal over the top two rho layers at every T and Ye
# (dirty_synthetic_options()'s StiffenDefect, mimicking the LS220/SRO acausal
# high-density corner of eos-causality-repair.md S2). What must hold here is
# (a) the stage ran and detected the corner, (b) it capped nodes, (c) it did
# not revert, and (d) it did not trade monotonicity for causality. What must
# NOT be asserted is a zero residual: the default synthetic grid's rho axis is
# 0.256 dex per cell, coarse enough that the fitted cubic's second derivative
# -- which is what c_s^2 is built from -- carries a ~3% error on a capped
# profile. Under 1.2.0's 1% cs2_max/cs2_cap gap (cs2_cap = 0.99) that left
# 12,425 of 24,833 refined samples; under 1.3.0's 5% gap (0.95) the corner
# converges and 329 remain, all in interior runs of the preset's other
# defects, which the stage reports and never edits. tests/test_causal_cap.cpp
# plants the same defect on a rho-resolved grid, where the identical stage
# reaches zero.
cc_line=$(grep -E '^  causal-cap: ' "$T/dirty_repair.log" || true)
if [ -z "$cc_line" ]; then
  echo "FAIL: eos_repair log has no causal-cap summary line"
  exit 1
fi
echo "PASS: causal-cap ran on the dirty preset -- $cc_line"
case "$cc_line" in
  *REVERTED*)
    echo "FAIL: the causal-cap stage reverted on the dirty preset (its lexicographic backstop" \
      "rejected the projection -- see the 'rejected state' line in $T/dirty_repair.log)"
    exit 1
    ;;
esac
cc_before=$(echo "$cc_line" | sed -E 's/.*cs2_violations ([0-9]+) -> ([0-9]+).*/\1/')
cc_after=$(echo "$cc_line" | sed -E 's/.*cs2_violations ([0-9]+) -> ([0-9]+).*/\2/')
cc_nodes=$(echo "$cc_line" | grep -oE 'nodes_capped=[0-9]+' | cut -d= -f2)
if [ "$cc_before" -gt 0 ] && [ "$cc_after" -lt "$cc_before" ] && [ "${cc_nodes:-0}" -gt 0 ]; then
  echo "PASS: causal-cap detected and reduced the stiffened corner" \
    "(cs2 violation samples $cc_before -> $cc_after at (4,4,4), $cc_nodes logenergy nodes capped)"
else
  echo "FAIL: causal-cap did not detect/reduce the stiffened corner" \
    "(before=$cc_before after=$cc_after nodes=$cc_nodes)"
  exit 1
fi

# 1.2.0 seam-blend stage: the preset's SeamDefect (irho 13..15, jT 26..29;
# the default T-row trim drops jT 29 first, so it is blended over 26..28)
# must be found and blended, and "logpress" -- which only this stage edits --
# must appear in the log's entries.
sb_line=$(grep -E '^    seam: irho \[13,15\] jT \[26,28\]' "$T/dirty_repair.log" || true)
if [ -n "$sb_line" ] && grep -qE '^logpress \(' "$T/dirty_repair.log"; then
  echo "PASS: seam-blend found and blended the dirty preset's seam --$sb_line"
else
  echo "FAIL: seam-blend did not report the dirty preset's seam at irho [13,15], jT [26,28]" \
    "with logpress entries (see $T/dirty_repair.log)"
  exit 1
fi

# The stage edits "logenergy" only -- "entropy" must never gain an entry from
# it. The log lists every changed value as "<field> (irho,jT,kYe) old -> new",
# so a run with the stage off must produce exactly the same entropy entries.
# Both runs pin the 2.0.0 first-law refit off: it edits entropy after the
# cap, and its guard's choices depend on what the cap did.
expect_exit 1 "$REPAIR" "$T/dirty.h5" "$T/dirty_rep_norefit.h5" --no-first-law-refit \
  --log "$T/dirty_repair_norefit.log"
expect_exit 1 "$REPAIR" "$T/dirty.h5" "$T/dirty_rep_nocap.h5" --no-causal-cap \
  --no-first-law-refit --log "$T/dirty_repair_nocap.log"
s_with=$(grep -cE '^entropy \(' "$T/dirty_repair_norefit.log" || true)
s_without=$(grep -cE '^entropy \(' "$T/dirty_repair_nocap.log" || true)
if [ "$s_with" = "$s_without" ]; then
  echo "PASS: causal-cap changed no entropy value ($s_with entropy entries with and without it)"
else
  echo "FAIL: entropy entries differ with/without --no-causal-cap ($s_with vs $s_without)"
  exit 1
fi

# 12-13: --level adapter, table-free (M2c). --synthetic is exactly consistent
# and defect-free, so a clean report (exit 0) is required; --synthetic-dirty
# plants monotonicity/physicality pathologies the in-memory repair pass
# (auto-run by --level adapter) cannot fully clean up, so -- like Part B's
# real tables below -- either "clean" (0) or "found something to flag" (1)
# is an accepted outcome.
expect_exit 0 "$TEST" --level adapter --synthetic
set +e
"$TEST" --level adapter --synthetic-dirty >"$T/dirty_adapter.report.txt"
dirty_adapter_exit=$?
set -e
case "$dirty_adapter_exit" in
  0 | 1) echo "PASS: eos_test --level adapter --synthetic-dirty exit=$dirty_adapter_exit" ;;
  *)
    echo "FAIL: eos_test --level adapter --synthetic-dirty exited $dirty_adapter_exit (expected 0 or 1)"
    exit 1
    ;;
esac

# 14-16: --level con2prim, table-free (M3b, plus the M3e policy section).
# Same pattern as the adapter pair above: --synthetic is exactly consistent
# and defect-free (a clean round trip is required), --synthetic-dirty plants
# pathologies the in-memory repair pass cannot fully clean up, so either
# outcome is accepted. --states 4000 keeps the clean run's Newton/fallback/
# round-trip statistics directly comparable to
# tests/test_con2prim_audit.cpp's own n_states=4000 acceptance test. The
# clean run's report is saved so step 16 can check the policy section
# explicitly (its own exit code is asserted by hand right below, since
# expect_exit cannot capture stdout).
set +e
"$TEST" --level con2prim --synthetic --states 4000 >"$T/clean_con2prim.report.txt"
clean_con2prim_exit=$?
set -e
if [ "$clean_con2prim_exit" -eq 0 ]; then
  echo "PASS (exit 0): $TEST --level con2prim --synthetic --states 4000"
else
  echo "FAIL (expected exit 0, got $clean_con2prim_exit): $TEST --level con2prim --synthetic --states 4000"
  exit 1
fi

# 16 (M3e): the invalid-state policy section of that same clean run
# (entropy_eos/core/state_policy.hpp, reported by check_con2prim()). On a
# defect-free synthetic table the policy layer must be completely transparent
# on the sampled (valid) states AND its broken-state battery must pass; both
# already feed the exit code above via con2prim_needs_attention(), so this
# only pins down WHICH of the two would have failed if it ever does.
if grep -q '^policy battery result: PASS' "$T/clean_con2prim.report.txt" &&
  grep -q '^policy warm-set: n_valid_touched=0 ' "$T/clean_con2prim.report.txt"; then
  echo "PASS: --level con2prim --synthetic policy section clean (battery PASS, zero false positives)"
else
  echo "FAIL: --level con2prim --synthetic policy section not clean:"
  grep -E '^policy' "$T/clean_con2prim.report.txt" || true
  exit 1
fi

set +e
"$TEST" --level con2prim --synthetic-dirty >"$T/dirty_con2prim.report.txt"
dirty_con2prim_exit=$?
set -e
case "$dirty_con2prim_exit" in
  0 | 1) echo "PASS: eos_test --level con2prim --synthetic-dirty exit=$dirty_con2prim_exit" ;;
  *)
    echo "FAIL: eos_test --level con2prim --synthetic-dirty exited $dirty_con2prim_exit (expected 0 or 1)"
    exit 1
    ;;
esac

echo "=== Part B: real tables (skipped gracefully if absent) ==="

# run_real_table PATH NAME -- exercises eos_test/eos_repair on one real
# stellarcollapse-format table. eos_test/eos_repair on the *raw* table may
# legitimately report "clean" (0) or "found something to flag/repair" (1).
# Non-finite values in fields the pipeline does not interpret are a reported
# violation class, not fatal (the shipped LS220 table genuinely carries a few
# Inf points in "cs2"/"gamma"; they pass through the writer byte-identically
# and land in the exit-1 set). Fatal (2) -- non-finite/missing logenergy or
# entropy, broken axes -- is kept as a handled outcome for arbitrary tables a
# user may drop in: it has no repaired output to exercise further, so the
# rest of this function is skipped for it. Otherwise, what must hold after
# repair is: (a) re-repairing the repaired output is a no-op (idempotence,
# checked through a full second run -- see below), and
# (b) the two nonmonotone-T classes -- the ones repair_table() actually
# targets -- are gone, checked here via --csv (a class's CSV is only written
# when its count > 0, so the assertion is "the file must not exist"). Some
# real tables also carry tiny negative entropies at cold corners
# (entropy_negative), which repair_table() does not touch and so may persist
# after repair -- that's fine, it only affects eos_test's exit code (0 vs 1),
# not this table's structural cleanliness.
run_real_table() {
  local path="$1"
  local name="$2"
  # Optional extra args (e.g. "--m-B 1.67492749804e-24" for SRO's measured
  # neutron-mass baryon convention, CODE.md "M2 empirical findings") --
  # applied to every eos_test and eos_repair run below (since 2.0.0 the
  # default first-law refit makes the repair depend on m_B too), unquoted so
  # it word-splits into separate argv entries.
  local extra_args="${3:-}"

  if [ ! -f "$path" ]; then
    echo "skipped: $name ($path not found)"
    return
  fi

  local raw_report="$T/${name}.report.txt"
  local test_exit=0
  set +e
  "$TEST" "$path" $extra_args >"$raw_report"
  test_exit=$?
  set -e
  case "$test_exit" in
    0 | 1 | 2) echo "PASS: eos_test $name (raw) exit=$test_exit" ;;
    *)
      echo "FAIL: eos_test $name (raw) exited $test_exit (expected 0, 1, or 2)"
      exit 1
      ;;
  esac

  if [ "$test_exit" -eq 2 ]; then
    echo "SUMMARY $name: raw table has a fatal structural problem (see $raw_report);" \
      "repair is refused by design, further checks skipped for this table"
    return
  fi

  local rep="$T/${name}_rep.h5"
  local repair_out="$T/${name}_repair.out"
  local repair_exit=0
  set +e
  "$REPAIR" "$path" "$rep" $extra_args >"$repair_out"
  repair_exit=$?
  set -e
  case "$repair_exit" in
    0 | 1) echo "PASS: eos_repair $name exit=$repair_exit" ;;
    *)
      echo "FAIL: eos_repair $name exited $repair_exit (expected 0 or 1)"
      exit 1
      ;;
  esac

  # Idempotence, asserted through the WRITE path -- a full second eos_repair
  # run on the first run's output, which is what a user chaining repairs
  # actually does and the only way to exercise the provenance-group handling.
  # All four real tables are one-run fixed points since M3j, so the required
  # outcome is exit 0 plus "no changes; no new provenance group": the output
  # is a byte-faithful copy carrying the first run's "/repair" group and
  # nothing else.
  #
  # Both halves of that used to fail on SFHo (CODE.md "DD2 / SFHo empirical
  # findings"). Its causal-cap stage was cut off mid-descent by a fixed
  # 8-round budget and needed four chained runs to converge, and the chaining
  # itself was impossible anyway -- eos_repair refused to append a second
  # "/repair" group to an already-repaired file and exited 2, after writing
  # the output, even when the run had found nothing to change. M3j made the
  # stage run while it improves (so one run converges) and made a re-repair a
  # first-class operation (a run that changes nothing records nothing; a run
  # that changes something appends "/repair_2"). A regression in either shows
  # up here as a nonzero exit.
  local rerep="$T/${name}_rep2.h5"
  local recheck_out="$T/${name}_recheck.out"
  local recheck_exit=0
  set +e
  "$REPAIR" "$rep" "$rerep" $extra_args >"$recheck_out"
  recheck_exit=$?
  set -e
  if [ "$recheck_exit" -eq 0 ] && grep -q "no new provenance group" "$recheck_out"; then
    echo "PASS: eos_repair $name is a one-run fixed point (re-repair: exit 0, no changes," \
      "no new provenance group)"
  else
    echo "FAIL: re-repairing $name exited $recheck_exit (expected 0, zero changes). A residual" \
      "here means the causal-cap loop stopped before it had converged -- check whether it hit" \
      "RepairOptions::causal_rounds_max (the runaway backstop, not a working budget: see the" \
      "'causal-cap: round..._violations=' progress line in $recheck_out)."
    cat "$recheck_out"
    exit 1
  fi
  # The group layout that goes with it: the raw tables carry no repair group,
  # so the first run writes "/repair" and the second must inherit that one and
  # add none. Best-effort, as in Part A's step 6c.
  if command -v h5ls >/dev/null 2>&1; then
    local n_groups
    n_groups=$(h5ls "$rerep" | grep -cE '^repair(_[0-9]+)?[[:space:]]+Group' || true)
    if [ "$n_groups" -eq 1 ]; then
      echo "PASS: re-repaired $name carries exactly one (inherited) repair group"
    else
      echo "FAIL: re-repaired $name has $n_groups repair groups (expected 1)"
      exit 1
    fi
  fi
  rm -f "$rerep" # a full-size copy of a multi-hundred-MB table; nothing below reads it

  local rep_report="$T/${name}_rep.report.txt"
  local rep_test_exit=0
  set +e
  "$TEST" "$rep" --csv "$T/${name}_rep" $extra_args >"$rep_report"
  rep_test_exit=$?
  set -e
  case "$rep_test_exit" in
    0 | 1) echo "PASS: eos_test $name (repaired) exit=$rep_test_exit" ;;
    *)
      echo "FAIL: eos_test $name (repaired) exited $rep_test_exit (expected 0 or 1)"
      exit 1
      ;;
  esac

  # The classes repair_table() actually targets must be gone; --csv only
  # writes a class's file when its count > 0, so "file absent" is the check.
  if [ -f "$T/${name}_rep_entropy_nonmonotone_T.csv" ] || [ -f "$T/${name}_rep_logenergy_nonmonotone_T.csv" ]; then
    echo "FAIL: repaired $name still shows entropy/logenergy nonmonotone-T violations"
    exit 1
  fi
  echo "PASS: repaired $name has zero entropy/logenergy nonmonotone-T violations"

  # --level adapter (M2c): auto-repair path (eos_test repairs in memory
  # itself, from the *original* raw table -- not $rep -- since that is the
  # tool's own documented default flow). "clean" (0) or "found something to
  # flag" (1) are both accepted outcomes, exactly like the raw check_table
  # run above; a real table's own audit statistics are pulled from the saved
  # report below for the summary line.
  local adapter_report="$T/${name}_adapter.report.txt"
  local adapter_test_exit=0
  set +e
  "$TEST" --level adapter "$path" $extra_args >"$adapter_report"
  adapter_test_exit=$?
  set -e
  case "$adapter_test_exit" in
    0 | 1) echo "PASS: eos_test --level adapter $name exit=$adapter_test_exit" ;;
    *)
      echo "FAIL: eos_test --level adapter $name exited $adapter_test_exit (expected 0 or 1)"
      exit 1
      ;;
  esac

  # --level con2prim (M3b): same auto-repair-then-build flow, over the
  # con2prim round-trip audit (con2prim-entropy-rapidity.md deliverable 2).
  # "clean" (0) or "found something to flag" (1) are both accepted outcomes,
  # exactly like the adapter run above (CODE.md "Open decisions" #4:
  # residual multi-root pockets are documented, accept-and-guard); a real
  # table's own audit statistics are pulled from the saved report below for
  # the summary line. --states 8000 keeps this guarded integration smoke
  # test's runtime bounded while still exercising a real sample size.
  local con2prim_report="$T/${name}_con2prim.report.txt"
  local con2prim_test_exit=0
  set +e
  "$TEST" --level con2prim "$path" --states 8000 $extra_args >"$con2prim_report"
  con2prim_test_exit=$?
  set -e
  case "$con2prim_test_exit" in
    0 | 1) echo "PASS: eos_test --level con2prim $name exit=$con2prim_test_exit" ;;
    *)
      echo "FAIL: eos_test --level con2prim $name exited $con2prim_test_exit (expected 0 or 1)"
      exit 1
      ;;
  esac

  # Best-effort extraction of "N value(s) changed" from eos_repair's summary
  # (RepairResult::print()'s "  <field>: N value(s) changed[, ...]" lines),
  # for the one-line summary below; "?" if the format ever changes.
  local s_changed e_changed
  s_changed=$( (grep -E '^  entropy:' "$repair_out" || true) | grep -oE '[0-9]+' | head -1)
  e_changed=$( (grep -E '^  logenergy:' "$repair_out" || true) | grep -oE '[0-9]+' | head -1)
  s_changed=${s_changed:-?}
  e_changed=${e_changed:-?}

  # M2d-1: violations3d_remaining per field, from eos_repair's own
  # RepairResult::print() output (the "    spline-safe-3d: rounds_used=...
  # points_diffused=... violations_remaining=..." line nested under each
  # field's "  <field>: N value(s) changed" block -- -A3 spans the
  # "spline-safe:" line, the always-present "spline-safe rounds histogram:"
  # label line (RepairResult::print() prints it whenever spline_safe ran,
  # regardless of whether any column needed a round), and the
  # "spline-safe-3d:" line itself).
  local s_v3d e_v3d
  s_v3d=$( (grep -A3 -E '^  entropy:' "$repair_out" || true) | grep -oE 'violations_remaining=[0-9]+' |
    head -1 | cut -d= -f2)
  e_v3d=$( (grep -A3 -E '^  logenergy:' "$repair_out" || true) | grep -oE 'violations_remaining=[0-9]+' |
    head -1 | cut -d= -f2)
  s_v3d=${s_v3d:-?}
  e_v3d=${e_v3d:-?}

  # M3f causal-cap: the stage's own summary block in the same eos_repair
  # output ("  causal-cap: rounds_used=... nodes_capped=... cs2_violations A
  # -> B (4,4,4)" plus its two nested lines). On a real table the acausal
  # high-density corner is genuine table physics (eos-causality-repair.md S2),
  # so a large `capped` count and a large drop in `cs2_before -> cs2_after`
  # are the expected outcome, while the residual is dominated by the interior
  # sigma_T-pocket spikes the stage reports and never edits.
  local cc_line cc_scope cc_before cc_after cc_nodes cc_rounds cc_interior cc_nonpos cc_rev
  cc_line=$( (grep -E '^  causal-cap: ' "$repair_out" || true) | head -1)
  cc_scope=$( (grep -E '^    causal-cap scope: ' "$repair_out" || true) | head -1)
  cc_before=$(echo "$cc_line" | sed -nE 's/.*cs2_violations ([0-9]+) -> ([0-9]+).*/\1/p')
  cc_after=$(echo "$cc_line" | sed -nE 's/.*cs2_violations ([0-9]+) -> ([0-9]+).*/\2/p')
  cc_nodes=$(echo "$cc_line" | grep -oE 'nodes_capped=[0-9]+' | cut -d= -f2)
  cc_rounds=$(echo "$cc_line" | grep -oE 'rounds_used=[0-9]+' | cut -d= -f2)
  cc_interior=$(echo "$cc_scope" | grep -oE 'interior_untouched=[0-9]+' | cut -d= -f2)
  cc_nonpos=$(echo "$cc_scope" | grep -oE 'cs2_nonpositive=[0-9]+' | cut -d= -f2)
  case "$cc_line" in *REVERTED*) cc_rev=yes ;; *) cc_rev=no ;; esac

  # The stage's lexicographic backstop guarantees this; check it, since it is
  # the one causal-cap property that must hold for ANY table a user drops in.
  if [ -n "$cc_before" ] && [ -n "$cc_after" ] && [ "$cc_after" -gt "$cc_before" ]; then
    echo "FAIL: causal-cap left $name with MORE cs2 violations than before" \
      "($cc_before -> $cc_after at (4,4,4)); its backstop should have reverted"
    exit 1
  fi
  echo "PASS: causal-cap $name cs2 violation samples $cc_before -> $cc_after at (4,4,4)" \
    "(${cc_nodes:-?} logenergy nodes capped, reverted=$cc_rev)"
  cc_before=${cc_before:-?}
  cc_after=${cc_after:-?}
  cc_nodes=${cc_nodes:-?}
  cc_rounds=${cc_rounds:-?}
  cc_interior=${cc_interior:-?}
  cc_nonpos=${cc_nonpos:-?}

  # Best-effort extraction of the adapter report's headline numbers
  # (AdapterReport::print()'s "kappa=...", "<class>: count=... max=...",
  # its "  quantiles: p50=... p90=... p99=... p999=... max=..." follow-up
  # line for delta_T/delta_p (see QuantileStats), and "physicality soak:
  # ... maxiter_count=... evals_per_sec=..." lines), for the summary line
  # below; "?" if a line is ever absent.
  local a_kappa a_rt_count a_dT_max a_dp_max a_dT_p99 a_dp_p99 a_sigma_count a_maxiter a_evals
  a_kappa=$( (grep -E '^kappa=' "$adapter_report" || true) | head -1 | cut -d= -f2)
  a_rt_count=$( (grep -E '^roundtrip_T:' "$adapter_report" || true) | grep -oE 'count=[0-9]+' | head -1 |
    cut -d= -f2)
  a_dT_max=$( (grep -E '^delta_T:' "$adapter_report" || true) | grep -oE 'max=[0-9.eE+-]+' | head -1 |
    cut -d= -f2)
  a_dp_max=$( (grep -E '^delta_p:' "$adapter_report" || true) | grep -oE 'max=[0-9.eE+-]+' | head -1 |
    cut -d= -f2)
  # p99 comes from the "quantiles:" line immediately following the
  # "delta_T:"/"delta_p:" header line -- -A1 grabs both lines, and "p99="
  # cannot match inside "p999=" (different key), so this is unambiguous.
  a_dT_p99=$( (grep -A1 -E '^delta_T:' "$adapter_report" || true) | grep -oE 'p99=[0-9.eE+-]+' | head -1 |
    cut -d= -f2)
  a_dp_p99=$( (grep -A1 -E '^delta_p:' "$adapter_report" || true) | grep -oE 'p99=[0-9.eE+-]+' | head -1 |
    cut -d= -f2)
  a_sigma_count=$( (grep -E '^spline_sigma_u_nonpositive:' "$adapter_report" || true) |
    grep -oE 'count=[0-9]+' | head -1 | cut -d= -f2)
  # M3f: the adapter audit's own class C causality map -- the independent
  # confirmation that eos_repair's causal-cap stage did what its own summary
  # says (this report is built from the SAME raw table, repaired in memory by
  # eos_test itself, so the two paths agree only if the stage is reproducible).
  local a_cs2_count a_cs2_max
  a_cs2_count=$( (grep -E '^cs2_acausal:' "$adapter_report" || true) | grep -oE 'count=[0-9]+' |
    head -1 | cut -d= -f2)
  a_cs2_max=$( (grep -E '^cs2_acausal:' "$adapter_report" || true) | grep -oE 'max=[0-9.eE+-]+' |
    head -1 | cut -d= -f2)
  a_cs2_count=${a_cs2_count:-?}
  a_cs2_max=${a_cs2_max:-?}
  a_maxiter=$( (grep -E '^physicality soak:' "$adapter_report" || true) | grep -oE 'maxiter_count=[0-9]+' |
    head -1 | cut -d= -f2)
  a_evals=$( (grep -E '^physicality soak:' "$adapter_report" || true) | grep -oE 'evals_per_sec=[0-9.eE+-]+' |
    head -1 | cut -d= -f2)
  a_kappa=${a_kappa:-?}
  a_rt_count=${a_rt_count:-?}
  a_dT_max=${a_dT_max:-?}
  a_dp_max=${a_dp_max:-?}
  a_dT_p99=${a_dT_p99:-?}
  a_dp_p99=${a_dp_p99:-?}
  a_sigma_count=${a_sigma_count:-?}
  a_maxiter=${a_maxiter:-?}
  a_evals=${a_evals:-?}

  # Best-effort extraction of the con2prim report's headline numbers
  # (Con2PrimReport::print()'s "warm: n_newton=... n_fallback=...
  # n_failed_total=..." line, its "rt_tau quantiles: p50=... p99=...
  # max=..." line, and its "solves_per_sec_warm=... solves_per_sec_cold=..."
  # line), for the summary line below; "?" if a line is ever absent.
  local c_newton c_fallback c_failed c_rt_tau_p99 c_rt_tau_max c_solves_warm c_solves_cold
  c_newton=$( (grep -E '^warm:' "$con2prim_report" || true) | grep -oE 'n_newton=[0-9]+' | head -1 |
    cut -d= -f2)
  c_fallback=$( (grep -E '^warm:' "$con2prim_report" || true) | grep -oE 'n_fallback=[0-9]+' | head -1 |
    cut -d= -f2)
  c_failed=$( (grep -E '^warm:' "$con2prim_report" || true) | grep -oE 'n_failed_total=[0-9]+' | head -1 |
    cut -d= -f2)
  # "p99=" cannot match inside "p999=" (different key, see the adapter
  # extraction above for the same reasoning).
  c_rt_tau_p99=$( (grep -E '^rt_tau quantiles:' "$con2prim_report" || true) | grep -oE 'p99=[0-9.eE+-]+' |
    head -1 | cut -d= -f2)
  c_rt_tau_max=$( (grep -E '^rt_tau quantiles:' "$con2prim_report" || true) | grep -oE ' max=[0-9.eE+-]+' |
    head -1 | cut -d= -f2)
  c_solves_warm=$( (grep -oE 'solves_per_sec_warm=[0-9.eE+-]+' "$con2prim_report" || true) | head -1 |
    cut -d= -f2)
  c_solves_cold=$( (grep -oE 'solves_per_sec_cold=[0-9.eE+-]+' "$con2prim_report" || true) | head -1 |
    cut -d= -f2)
  c_newton=${c_newton:-?}
  c_fallback=${c_fallback:-?}
  c_failed=${c_failed:-?}
  c_rt_tau_p99=${c_rt_tau_p99:-?}
  c_rt_tau_max=${c_rt_tau_max:-?}
  c_solves_warm=${c_solves_warm:-?}
  c_solves_cold=${c_solves_cold:-?}

  # M3e policy section of the same con2prim report
  # (Con2PrimReport::print()'s "policy: ...", "policy warm-set: ..." and
  # "policy battery result: PASS|FAIL|EMPTY" lines). All best-effort, "?" if
  # a line is ever absent -- e.g. if the policy pass is ever turned off.
  # Interventions on a real table are EXPECTED to be nonzero (they absorb the
  # solver's own documented failure tail, CODE.md M3 open item (i)); the two
  # that must stay clean are the false-positive count and the battery, and
  # both already feed eos_test's exit code through
  # con2prim_needs_attention(), so this is a reporting line, not a second
  # gate.
  local c_pol_interv c_pol_fp c_pol_battery
  c_pol_interv=$( (grep -E '^policy warm-set: n_interventions=' "$con2prim_report" || true) |
    grep -oE 'n_interventions=[0-9]+' | head -1 | cut -d= -f2)
  c_pol_fp=$( (grep -E '^policy warm-set: n_valid_touched=' "$con2prim_report" || true) |
    grep -oE 'n_valid_touched=[0-9]+' | head -1 | cut -d= -f2)
  c_pol_battery=$( (grep -E '^policy battery result:' "$con2prim_report" || true) |
    grep -oE 'result: [A-Z]+' | head -1 | cut -d' ' -f2)
  c_pol_interv=${c_pol_interv:-?}
  c_pol_fp=${c_pol_fp:-?}
  c_pol_battery=${c_pol_battery:-?}

  echo "SUMMARY $name: eos_test(raw)=$test_exit eos_repair=$repair_exit" \
    "eos_test(repaired)=$rep_test_exit entropy_repaired=$s_changed logenergy_repaired=$e_changed" \
    "violations3d_remaining_entropy=$s_v3d violations3d_remaining_logenergy=$e_v3d" \
    "causal_cap_nodes=$cc_nodes causal_cap_rounds=$cc_rounds causal_cap_reverted=$cc_rev" \
    "cs2_violations_before=$cc_before cs2_violations_after=$cc_after" \
    "cs2_interior_untouched=$cc_interior cs2_nonpositive=$cc_nonpos" \
    "eos_test(adapter)=$adapter_test_exit kappa=$a_kappa roundtrip_T_count=$a_rt_count" \
    "delta_T_max=$a_dT_max delta_T_p99=$a_dT_p99 delta_p_max=$a_dp_max delta_p_p99=$a_dp_p99" \
    "sigma_monotonicity_count=$a_sigma_count adapter_cs2_acausal=$a_cs2_count" \
    "adapter_cs2_acausal_max=$a_cs2_max maxiter_count=$a_maxiter evals_per_sec=$a_evals" \
    "eos_test(con2prim)=$con2prim_test_exit c2p_newton=$c_newton c2p_fallback=$c_fallback" \
    "c2p_failed=$c_failed rt_tau_p99=$c_rt_tau_p99 rt_tau_max=$c_rt_tau_max" \
    "solves_per_sec_warm=$c_solves_warm solves_per_sec_cold=$c_solves_cold" \
    "policy_interventions=$c_pol_interv policy_false_positives=$c_pol_fp" \
    "policy_battery=$c_pol_battery"
}

run_real_table "tables/LS220_234r_136t_50y_analmu_20091212_SVNr26.h5" "LS220"
# SRO's measured baryon-mass convention is the neutron mass, not the default
# amu (CODE.md "M2 empirical findings": rebuilding with m_neutron_g collapses
# the delta_T fidelity quantiles from a flat ~8.7e-3 to ~1.6e-5) -- passed to
# every eos_test and eos_repair run inside run_real_table() via extra_args.
run_real_table "tables/LS220_3335_rho391_temp163_ye66.h5" "SRO" "--m-B 1.67492749804e-24"
# DD2 and SFHo (Hempel-Schaffner-Bielich NSE tabulations of Typel et al.'s DD2
# and Steiner-Hempel-Fischer's SFHo; see tables/README.md). Their baryon-mass
# convention was measured the same way SRO's was (CODE.md "M2 empirical
# findings"): at the DEFAULT amu their delta_T fidelity quantiles sit at
# p50 = 4.4e-4 (DD2) / 4.0e-4 (SFHo), and forcing --m-B 1.67492749804e-24
# (m_n) instead pushes them *up* onto the same flat p50 = 8.67e-3 =
# m_n/m_u - 1 plateau that identified SRO's convention -- so these two are
# amu tables and, unlike SRO, take no extra_args.
run_real_table "tables/Hempel_DD2EOS_rho234_temp180_ye60_version_1.1_20120817.h5" "DD2"
run_real_table "tables/Hempel_SFHoEOS_rho222_temp180_ye60_version_1.1_20120817.h5" "SFHo"

echo "=== integration tests passed ==="
