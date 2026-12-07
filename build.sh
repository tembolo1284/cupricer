#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROFILE=cuda126
BUILD_TYPE=Release

usage() {
    cat <<'HELP'
Usage: ./build.sh [--cuda126 | --cpu | --system] [--debug] COMMAND [ARGS...]

Profiles:
  --cuda126  CUDA 12.6, GCC 11, Ada native code (default)
  --cpu      CPU-only build using the default C++ compiler
  --system   CUDA build using the system/default toolkit and compilers
  --debug    Use Debug and a separate build directory

Commands:
  configure [CMAKE_ARGS...]  Configure without building
  build [CMAKE_ARGS...]      Configure, then build; does not run tests
  run [TARGET] [ARGS...]     Run an existing executable; does not build
  test [CTEST_ARGS...]       Run existing tests; does not build
  benchmark [ARGS...]        Run the path benchmark; does not build
  risk [ARGS...]             Run the Greeks/portfolio benchmark; does not build
  bermudan [ARGS...]         Run the early-exercise demo; does not build
  study [ARGS...]            Run exercise convergence studies; does not build
  timing [ARGS...]           Run GPU clock diagnostics; does not build
  pde [ARGS...]              Run the American PDE demo; does not build
  bounds [ARGS...]           Run Bermudan primal-dual bounds; does not build
  sanitize [SUITE]           Run all four device tools; default suite: pde
  check                      Build, run CTest, then sanitize PDE and dual in CUDA builds
  clean                      Clean outputs, retaining CMake configuration
  help                       Show this help

Run targets:
  demo         path_demo (default for CUDA)
  pricer       mc_pricer
  benchmark    path_benchmark (default for CPU)
  risk         risk_benchmark
  bermudan     bermudan_demo (CPU and CUDA)
  study        exercise_study (CPU and CUDA)
  timing       timing_probe (CUDA only)
  pde          pde_demo (CPU and CUDA)
  bounds       dual_demo (CPU and CUDA)
  reductions   mc_benchmark

Examples:
  ./build.sh build
  ./build.sh test
  ./build.sh run
  ./build.sh risk 100000 4 5
  ./build.sh bermudan 65536 262144 4
  ./build.sh study quick both atm-put 4
  ./build.sh timing 262144 20 3 128
  ./build.sh pde 400 800 16
  ./build.sh sanitize pde
  ./build.sh check
  ./build.sh --cpu build
  ./build.sh --cpu test -R RiskCPU
  ./build.sh --cpu risk 100000 8 5
  ./build.sh --debug build
  ./build.sh clean

Environment overrides:
  QMC_JOBS                Parallel build jobs (default: nproc, or 4)
  QMC_COMPUTE_SANITIZER   Explicit Compute Sanitizer executable
  QMC_CUDA_ROOT           Pinned toolkit root (default: /usr/local/cuda-12.6)
  QMC_CXX_COMPILER        C++ compiler (pinned default: /usr/bin/g++-11)
  QMC_CUDA_HOST_COMPILER  nvcc host compiler (pinned default: C++ compiler above)
  QMC_CUDA_ARCHITECTURES  Target architecture (pinned default: 89-real)

The cuda126 profile gives its selected toolkit libraries runtime priority for
configure/build, test, run, sanitize, and check. CPU/system profiles retain your
environment. The change applies to this script and its children only.

Sanitizer suites: pde, dual, risk, bermudan, paths, european, all.
check runs the full CTest suite plus all four tools on the PDE and dual GPU tests.
CPU check runs build and CTest only. No performance threshold is imposed.

Compiler/toolkit changes require a fresh build directory. Use CMake directly
with a new directory for such changes; clean retains the existing cache.
HELP
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

need() {
    command -v "$1" >/dev/null 2>&1 ||
        fail "Required command not found: $1"
}

while (($#)); do
    case "$1" in
        --cuda126) PROFILE=cuda126; shift ;;
        --cpu) PROFILE=cpu; shift ;;
        --system) PROFILE=system; shift ;;
        --debug) BUILD_TYPE=Debug; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        -*) fail "Unknown option: $1. Use ./build.sh help." ;;
        *) break ;;
    esac
done

COMMAND="${1:-help}"

if (($#)); then
    shift
fi

BUILD_DIR="$ROOT_DIR/build-$PROFILE"

if [[ "$BUILD_TYPE" == Debug ]]; then
    BUILD_DIR+=-debug
fi

configured() {
    [[ -f "$BUILD_DIR/CMakeCache.txt" ]] ||
        fail "Build directory is not configured: $BUILD_DIR. Run build with the same profile/debug options."
}

prepare_runtime() {
    [[ "$PROFILE" == cuda126 ]] || return 0

    local toolkit="${QMC_CUDA_ROOT:-/usr/local/cuda-12.6}"
    local entry joined=""
    local -a candidates=(
        "$toolkit/lib64"
        "$toolkit/targets/x86_64-linux/lib"
    )

    local found=0
    for entry in "${candidates[@]}"; do
        [[ ! -d "$entry" ]] || found=1
    done

    ((found)) ||
        fail "CUDA library directories missing under $toolkit"

    if [[ -d /usr/lib/wsl/lib ]]; then
        candidates+=(/usr/lib/wsl/lib)
    fi

    local -a inherited=()
    IFS=: read -r -a inherited <<< "${LD_LIBRARY_PATH:-}"
    candidates+=("${inherited[@]}")

    for entry in "${candidates[@]}"; do
        [[ -n "$entry" ]] || continue

        case ":$joined:" in
            *":$entry:"*) continue ;;
        esac

        joined+="${joined:+:}$entry"
    done

    export LD_LIBRARY_PATH="$joined"
}

build_project() {
    local jobs="${QMC_JOBS:-}"

    if [[ -z "$jobs" ]]; then
        if command -v nproc >/dev/null 2>&1; then
            jobs="$(nproc)"
        else
            jobs=4
        fi
    fi

    [[ "$jobs" =~ ^[1-9][0-9]*$ ]] ||
        fail "QMC_JOBS must be a positive integer"

    prepare_runtime
    configure "$@"
    cmake --build "$BUILD_DIR" --parallel "$jobs"
}

run_tests() {
    need ctest
    configured
    prepare_runtime

    ctest --test-dir "$BUILD_DIR" --output-on-failure "$@"
}

sanitize() {
    [[ "$PROFILE" != cpu ]] ||
        fail "Device sanitizers require a CUDA profile"

    local suite="${1:-pde}"
    local -a executables=()

    case "$suite" in
        pde)
            executables=(test_pde_gpu)
            ;;
        dual)
            executables=(test_dual_gpu)
            ;;
        risk)
            executables=(test_risk_gpu)
            ;;
        bermudan)
            executables=(test_bermudan_gpu)
            ;;
        paths)
            executables=(test_paths_gpu)
            ;;
        european)
            executables=(test_european)
            ;;
        all)
            executables=(
                test_european
                test_paths_gpu
                test_risk_gpu
                test_bermudan_gpu
                test_pde_gpu
                test_dual_gpu
            )
            ;;
        *)
            fail "Unknown sanitizer suite: $suite"
            ;;
    esac

    prepare_runtime

    local tool="${QMC_COMPUTE_SANITIZER:-}"

    if [[ -z "$tool" ]]; then
        if [[ "$PROFILE" == cuda126 ]]; then
            tool="${QMC_CUDA_ROOT:-/usr/local/cuda-12.6}/bin/compute-sanitizer"
        else
            tool=compute-sanitizer
        fi
    fi

    need "$tool"

    local executable mode

    for executable in "${executables[@]}"; do
        [[ -x "$BUILD_DIR/$executable" ]] ||
            fail "Missing $executable. Build this profile with testing enabled first."
    done

    for executable in "${executables[@]}"; do
        for mode in memcheck initcheck racecheck synccheck; do
            printf 'Checking %s with %s\n' "$executable" "$mode"

            "$tool" \
                --tool "$mode" \
                --error-exitcode 1 \
                "$BUILD_DIR/$executable"
        done
    done
}

configure() {
    need cmake
    prepare_runtime

    local -a options=(
        -S "$ROOT_DIR"
        -B "$BUILD_DIR"
        "-DCMAKE_BUILD_TYPE=$BUILD_TYPE"
    )

    if [[ ! -f "$BUILD_DIR/CMakeCache.txt" ]] &&
        command -v ninja >/dev/null 2>&1; then
        options+=(-G Ninja)
    fi

    if [[ "$PROFILE" == cpu ]]; then
        options+=(-DQMC_ENABLE_CUDA=OFF)
    else
        options+=(-DQMC_ENABLE_CUDA=ON)
    fi

    if [[ "$PROFILE" == cuda126 ]]; then
        local toolkit="${QMC_CUDA_ROOT:-/usr/local/cuda-12.6}"
        local cxx="${QMC_CXX_COMPILER:-/usr/bin/g++-11}"
        local host="${QMC_CUDA_HOST_COMPILER:-$cxx}"

        [[ -x "$toolkit/bin/nvcc" ]] ||
            fail "nvcc not found at $toolkit/bin/nvcc"

        need "$cxx"
        need "$host"

        options+=(
            "-DCMAKE_CUDA_COMPILER=$toolkit/bin/nvcc"
            "-DCUDAToolkit_ROOT=$toolkit"
            "-DCMAKE_CUDA_HOST_COMPILER=$host"
            "-DCMAKE_CXX_COMPILER=$cxx"
            "-DCMAKE_CUDA_ARCHITECTURES=${QMC_CUDA_ARCHITECTURES:-89-real}"
        )
    else
        if [[ -n "${QMC_CXX_COMPILER:-}" ]]; then
            options+=("-DCMAKE_CXX_COMPILER=$QMC_CXX_COMPILER")
        fi

        if [[ "$PROFILE" == system ]]; then
            if [[ -n "${QMC_CUDA_HOST_COMPILER:-}" ]]; then
                options+=(
                    "-DCMAKE_CUDA_HOST_COMPILER=$QMC_CUDA_HOST_COMPILER"
                )
            fi

            options+=(
                "-DCMAKE_CUDA_ARCHITECTURES=${QMC_CUDA_ARCHITECTURES:-native}"
            )
        fi
    fi

    cmake "${options[@]}" "$@"
}

run_target() {
    local target="$1"
    shift

    local executable

    case "$target" in
        demo) executable=path_demo ;;
        pricer) executable=mc_pricer ;;
        benchmark) executable=path_benchmark ;;
        reductions) executable=mc_benchmark ;;
        risk) executable=risk_benchmark ;;
        bermudan) executable=bermudan_demo ;;
        study) executable=exercise_study ;;
        timing) executable=timing_probe ;;
        pde) executable=pde_demo ;;
        bounds) executable=dual_demo ;;
        *) fail "Unknown run target: $target" ;;
    esac

    if [[ "$PROFILE" == cpu &&
          "$target" != benchmark &&
          "$target" != risk &&
          "$target" != bermudan &&
          "$target" != study &&
          "$target" != pde &&
          "$target" != bounds ]]; then
        fail "CPU-only mode provides benchmark, risk, bermudan, study, pde, and bounds targets."
    fi

    [[ -x "$BUILD_DIR/$executable" ]] ||
        fail "Executable missing. Run build for this profile first."

    prepare_runtime
    cd -- "$ROOT_DIR"

    exec "$BUILD_DIR/$executable" "$@"
}

case "$COMMAND" in
    help)
        usage
        ;;
    configure)
        configure "$@"
        ;;
    build)
        build_project "$@"
        ;;
    run)
        target=demo

        if [[ "$PROFILE" == cpu ]]; then
            target=benchmark
        fi

        if (($#)); then
            target="$1"
            shift
        fi

        run_target "$target" "$@"
        ;;
    benchmark)
        run_target benchmark "$@"
        ;;
    risk)
        run_target risk "$@"
        ;;
    bermudan)
        run_target bermudan "$@"
        ;;
    study)
        run_target study "$@"
        ;;
    timing)
        run_target timing "$@"
        ;;
    pde)
        run_target pde "$@"
        ;;
    bounds)
        run_target bounds "$@"
        ;;
    test)
        run_tests "$@"
        ;;
    sanitize)
        (($# <= 1)) ||
            fail "sanitize accepts one suite name"

        sanitize "${1:-pde}"
        ;;
    check)
        (($# == 0)) ||
            fail "check takes no arguments"

        build_project -DBUILD_TESTING=ON
        run_tests

        if [[ "$PROFILE" != cpu ]]; then
            sanitize pde
            sanitize dual
        fi

        printf 'Requested checks completed successfully.\n'
        ;;
    clean)
        (($# == 0)) ||
            fail "clean takes no arguments"

        need cmake
        configured

        cmake --build "$BUILD_DIR" --target clean
        ;;
    *)
        fail "Unknown command: $COMMAND. Use ./build.sh help."
        ;;
esac
