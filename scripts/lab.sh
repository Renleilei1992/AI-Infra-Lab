#!/usr/bin/env bash
# Entrypoint for the two Compose services. The service fixes the device.
set -euo pipefail
cd "$(dirname "$0")/.."
device=${1:-}
case "$device" in
    cpu|cuda) shift ;;
    *) echo "Use docker compose run --rm cpu|gpu <task>" >&2; exit 2 ;;
esac
task=${1:-help}
if (( $# )); then shift; fi
usage() {
    echo "Tasks: check, verify, test, layout, benchmark, ablation, toolchain, shell"
    echo "Examples: docker compose run --rm gpu verify"
    echo "          docker compose run --rm cpu benchmark --steps 10 --pairs 3"
}
check_env() { python scripts/check_env.py "$device"; }
run_tests() { python -m unittest discover -s tests -v "$@"; }
case "$task" in
    help|-h|--help) usage ;;
    check) check_env ;;
    verify)
        check_env
        run_tests
        python labs/01-profiling/benchmark.py --device "$device" --steps 3 --pairs 1
        echo "PASS: $device environment, tests and short training loop"
        ;;
    test) run_tests "$@" ;;
    layout) exec python labs/01-profiling/layout.py ;;
    benchmark|ablation)
        # Last value wins in argparse. Do not allow CLI overrides of the service.
        for arg in "$@"; do
            case "$arg" in
                --device|--device=*) echo "Select the device with the Compose service" >&2; exit 2 ;;
            esac
        done
        exec python "labs/01-profiling/$task.py" "$@" --device "$device"
        ;;
    toolchain)
        if [[ "$device" != cuda ]]; then echo "Use the gpu service" >&2; exit 2; fi
        nvcc --version
        c++ --version
        ;;
    shell) exec bash ;;
    *) usage >&2; exit 2 ;;
esac
