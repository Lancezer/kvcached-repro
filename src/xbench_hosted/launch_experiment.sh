#!/usr/bin/env bash
set -eu
exec "${THINKING_XBENCH_PYTHON:?Set the xbench interpreter before launching}" "$(dirname "$0")/launch_experiment.py" "$@"
