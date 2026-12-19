#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Scanning RankGuard/, RankGuard.lean, Solution.lean, Challenge.lean for banned cheat tokens ==="
if grep -rnE "(^|[^[:alnum:]_])(skipKernelTC|implemented_by|extern|native_decide|admit|axiom|opaque)([^[:alnum:]_]|$)" \
  RankGuard RankGuard.lean Solution.lean Challenge.lean; then
  echo "FAIL: Found forbidden cheat token!"
  exit 1
fi
echo "PASS: Zero banned cheat tokens in RankGuard/, RankGuard.lean, Solution.lean, Challenge.lean."

echo "=== 2. Scanning RankGuard modules and Solution.lean for proof sorrys ==="
if grep -rnE "^[[:space:]]*sorry([^[:alnum:]_]|$)|([^[:alnum:]_]|^)by[[:space:]]+sorry([^[:alnum:]_]|$)" \
  RankGuard RankGuard.lean Solution.lean; then
  echo "FAIL: Found sorry in RankGuard/, RankGuard.lean, or Solution.lean!"
  exit 1
fi
echo "PASS: Zero proof sorrys across RankGuard/, RankGuard.lean, and Solution.lean."
echo "NOTE: Challenge.lean intentionally contains Comparator placeholder sorrys (checked separately against Solution via lake comparator)."

if [[ "${1:-}" == "--full-clean" ]]; then
  echo "=== 3. Running full clean Lean 4 build (lake clean && lake build) ==="
  lake clean
else
  echo "=== 3. Running cold RankGuard package build (rm -rf .lake/build && lake build) ==="
  rm -rf .lake/build
fi
build_log="$(mktemp)"
trap 'rm -f "${build_log}"' EXIT
lake build 2>&1 | tee "${build_log}"
if grep -qiE "warning:" "${build_log}"; then
  echo "FAIL: Warnings detected during lake build!"
  exit 1
fi
echo "PASS: Cold build succeeded with 0 errors and 0 warnings."

echo "=== 4. Running built-in Lean kernel checker (RankGuard & Solution) ==="
ulimit -n 4096 2>/dev/null || true
lake env leanchecker RankGuard
lake env leanchecker Solution
echo "PASS: leanchecker verified all exported declarations in RankGuard and Solution."

echo "=== 5. Running Lean kernel #print axioms audit ==="
axioms_out="$(lake env lean --stdin <<'EOF'
import Solution

#print axioms RankGuard.localDeficit_eq_zero_of_not_mem
#print axioms RankGuard.localDeficit_pos_of_bruhatTitsSpan_pos
#print axioms RankGuard.adelic_matrix_product_inequality
#print axioms RankGuard.frobNorm_nonneg
#print axioms RankGuard.frobNorm_sq
#print axioms RankGuard.frobNorm_zero
#print axioms RankGuard.frobNorm_neg
#print axioms RankGuard.frobNorm_one
#print axioms RankGuard.frobNorm_add_le
#print axioms RankGuard.frobNorm_sub_le
#print axioms RankGuard.frobNorm_mul_le
#print axioms RankGuard.frobNorm_kronecker_eq
#print axioms RankGuard.frobNorm_reindex_eq
#print axioms RankGuard.frobNorm_submatrix_le
#print axioms RankGuard.int_matrix_unimodular_annihilate_rows
#print axioms RankGuard.one_sub_det_ne_zero_of_frob_lt_one
#print axioms RankGuard.det_sub_ne_zero_of_inv_mul_frob_lt_one
#print axioms RankGuard.norm_det_le_frob_div_sqrt_pow

#print axioms RankGuard.certified_rank_floor_single_layer
#print axioms RankGuard.certified_rank_floor_identity
#print axioms RankGuard.certified_rank_floor_rectangular
#print axioms RankGuard.underconstrained_scale_rank_spoof
#print axioms RankGuard.unbounded_precision_rank_collapse

#print axioms RankGuard.frobNorm_matProd_le
#print axioms RankGuard.frobNorm_kronPow_le
#print axioms RankGuard.frobNorm_kronPow_eq
#print axioms RankGuard.stabilityExponent_depth_eq
#print axioms RankGuard.matmul_two_error_expansion
#print axioms RankGuard.depth_M_matmul_certified_rank_floor
#print axioms RankGuard.kronecker_two_error_expansion
#print axioms RankGuard.depth_M_kronecker_certified_rank_floor
#print axioms RankGuard.critical_depth_collapse_witness
#print axioms RankGuard.critical_depth_zero_rank_spoof
#print axioms RankGuard.depth_M_certified_rank_floor
#print axioms RankGuard.critical_depth_rank_zero_collapse
#print axioms RankGuard.nonvacuity_single_layer_and_depth
EOF
)"
echo "${axioms_out}"

python3 - "${axioms_out}" <<'PY'
import re
import sys

out = sys.argv[1]
allowed = {"propext", "Classical.choice", "Quot.sound"}
entries = re.findall(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]", out, flags=re.S)
dep_lines = [ln.strip() for ln in out.splitlines() if "depends on axioms:" in ln]
expected = 36
if len(entries) != expected or len(dep_lines) != expected:
    print(f"FAIL: Expected {expected} audited theorems, got {len(entries)} entries / {len(dep_lines)} lines")
    sys.exit(1)
for thm, body in entries:
    axs = {a.strip() for a in body.split(",") if a.strip()}
    extra = axs - allowed
    if extra:
        print(f"FAIL: Non-standard axioms {extra} in {thm}")
        sys.exit(1)
print(f"PASS: All {len(entries)} audited declarations use only subsets of {sorted(allowed)}.")
PY
