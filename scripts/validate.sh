#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

CPU=false
SANITIZERS=false
BENCHMARK=false

for arg in "$@"; do
    case "$arg" in
        --cpu)
            CPU=true
            ;;
        --sanitizers)
            SANITIZERS=true
            ;;
        --benchmark)
            BENCHMARK=true
            ;;
        -h|--help)
            cat <<'HELP'
Usage: bash scripts/validate.sh [--cpu] [--sanitizers] [--benchmark]

Always builds Release with testing enabled and runs the full suite.

Options:
  --cpu         Use CPU-only mode instead of pinned CUDA 12.6
  --sanitizers  Run GPU memcheck, initcheck, racecheck, and synccheck
  --benchmark   Run the risk benchmark with fixed blocks and inspect results

Environment:
  QMC_VALIDATION_DIR      Output directory
  QMC_COMPUTE_SANITIZER   Explicit Compute Sanitizer executable
  QMC_VALIDATION_PATHS    Benchmark base paths (default: 1000000)
  QMC_VALIDATION_WORKERS  CPU workers (default: 8)
  QMC_VALIDATION_REPEATS  Timing repetitions (default: 5)
  QMC_VALIDATION_BLOCKS   GPU blocks per item (default: 304)

The default output is a timestamped validation directory in the repository.
HELP
            exit 0
            ;;
        *)
            printf 'Unknown option: %s\n' "$arg" >&2
            exit 1
            ;;
    esac
done

if $CPU && $SANITIZERS; then
    printf '%s\n' '--sanitizers requires a CUDA build' >&2
    exit 1
fi

OUTPUT="${QMC_VALIDATION_DIR:-$ROOT_DIR/validation-$(date -u +%Y%m%dT%H%M%SZ)}"

mkdir -p -- "$OUTPUT"
OUTPUT="$(cd -- "$OUTPUT" && pwd)"

profile=()
build_dir="$ROOT_DIR/build-cuda126"

if $CPU; then
    profile=(--cpu)
    build_dir="$ROOT_DIR/build-cpu"
fi

bash "$ROOT_DIR/build.sh" "${profile[@]}" \
    build -DBUILD_TESTING=ON \
    2>&1 | tee "$OUTPUT/build.log"

bash "$ROOT_DIR/build.sh" "${profile[@]}" \
    test \
    2>&1 | tee "$OUTPUT/tests.log"

if $SANITIZERS; then
    tool="${QMC_COMPUTE_SANITIZER:-${QMC_CUDA_ROOT:-/usr/local/cuda-12.6}/bin/compute-sanitizer}"

    if ! command -v "$tool" >/dev/null 2>&1; then
        printf \
            'Compute Sanitizer unavailable at %s; set QMC_COMPUTE_SANITIZER\n' \
            "$tool" >&2
        exit 1
    fi

    for check in memcheck initcheck racecheck synccheck; do
        "$tool" \
            --tool "$check" \
            --error-exitcode 1 \
            "$build_dir/test_risk_gpu" \
            '--gtest_filter=RiskGPUOptimized.*' \
            2>&1 | tee "$OUTPUT/$check.log"
    done
fi

if $BENCHMARK; then
    paths="${QMC_VALIDATION_PATHS:-1000000}"
    workers="${QMC_VALIDATION_WORKERS:-8}"
    repeats="${QMC_VALIDATION_REPEATS:-5}"
    blocks="${QMC_VALIDATION_BLOCKS:-304}"

    bash "$ROOT_DIR/build.sh" "${profile[@]}" \
        risk "$paths" "$workers" "$repeats" "$blocks" \
        | tee "$OUTPUT/risk.csv"

    python3 - "$OUTPUT/risk.csv" <<'PY'
import csv
import math
import sys

with open(sys.argv[1], newline="") as stream:
    rows = list(csv.DictReader(stream))

assert rows, "No benchmark rows"

maximum = 0.0

for row in rows:
    for field in ("kernel_ms", "total_ms"):
        value = float(row[field])
        assert math.isfinite(value) and value >= 0, (
            row["backend"],
            field,
            value,
        )

    if row["backend"] in (
        "gpu-batch-marginals",
        "gpu-individual",
    ):
        # Portfolio statistics are intentionally absent.
        continue

    for field in (
        "portfolio",
        "se",
        "analytic_target",
        "z",
        "total_ms_times_se_squared",
    ):
        assert math.isfinite(float(row[field])), (
            row["backend"],
            row["metric"],
            field,
        )

    assert float(row["se"]) >= 0

    maximum = max(
        maximum,
        abs(float(row["z"])),
    )

# A stochastic regression gate, not a proof of correctness.
assert maximum < 6, (
    f"Investigate largest absolute z-score: {maximum}"
)

print(
    "Benchmark checks passed; "
    f"largest absolute z-score={maximum:.3f}"
)
PY
fi

printf '\nCompleted requested checks. Logs: %s\n' "$OUTPUT"
