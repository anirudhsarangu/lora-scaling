#!/bin/bash
# Runs every experiment in parallel. Needs TINKER_API_KEY in the environment.
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY run.py --name zeroshot --rank 0                > logs/zeroshot.log 2>&1 &
$PY run.py --name r4_full   --rank 4               > logs/r4_full.log 2>&1 &
$PY run.py --name r32_full  --rank 32              > logs/r32_full.log 2>&1 &
$PY run.py --name r128_full --rank 128             > logs/r128_full.log 2>&1 &
$PY run.py --name r4_1500   --rank 4  --n_train 1500 > logs/r4_1500.log 2>&1 &
$PY run.py --name r32_1500  --rank 32 --n_train 1500 > logs/r32_1500.log 2>&1 &
wait
echo ALL DONE
