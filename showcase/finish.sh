#!/usr/bin/env bash
# After training: evaluate, export, check, build
set -e
PY=${PY:-python}
$PY -u -m studio.evaluate
$PY -m studio.report
$PY -m studio.export --run runs/main_s0
node tests/parity.mjs
node demo/build.mjs
