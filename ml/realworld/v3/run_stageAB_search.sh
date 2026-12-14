#!/bin/bash
# CPU-bound verification jobs of Stages A and B (sequential): reverse check of the real-world data, then the deep validation of the Mendeley candidates.
cd "$(dirname "$0")/../../.."
PY=.venv-plantify/Scripts/python.exe
$PY -m ml.realworld.v3.rw_vs_controlled > ml/realworld/v3/rw_vs_controlled.log 2>&1
$PY -m ml.realworld.v3.mendeley_candidates > ml/realworld/v3/mendeley_candidates.log 2>&1
echo DONE > ml/realworld/v3/stageAB_search.done
