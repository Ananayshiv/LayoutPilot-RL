#!/usr/bin/env bash
# Trains every run the results need. Finished runs are skipped and interrupted ones resume, so it is safe to rerun.
PY=${PY:-python}
one() { [ -f runs/$1/log.json ] || $PY -u -m studio.train --updates 500 --out runs/$1 "${@:2}" >> runs/$1.txt 2>&1; }
mkdir -p runs
for s in 0 1 2; do one main_s$s --seed $s; one myopic_s$s --seed $s --gamma 0 --lam 0; done
