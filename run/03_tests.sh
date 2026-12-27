#!/usr/bin/env bash
# Run the test suite (compiles the CUDA kernels on first use).
# Usage: bash run/03_tests.sh
source "$(dirname "$0")/common.sh"
activate
python -m pytest -q -rs
