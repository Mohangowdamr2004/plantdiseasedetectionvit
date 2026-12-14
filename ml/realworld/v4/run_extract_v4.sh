#!/bin/bash
# Sequential, one process at a time; stops at the first failure (no endless retry). Already-saved feature files are skipped by extract.py.
cd "$(dirname "$0")/../../.."
for m in vit_rw_v3 vit_rw_v2 mobilenetv2_rw_v3 mobilenetv2_rw_v2; do
  echo "=== $m start $(date +%H:%M:%S)"
  .venv-plantify/Scripts/python.exe -m ml.realworld.extract --sets v4_unsupcrop_dev v4_unsupcrop_test v3_train --models $m --workers 0 || { echo "=== $m FAILED $(date +%H:%M:%S)"; exit 1; }
  echo "=== $m done $(date +%H:%M:%S)"
done
echo "=== ALL DONE"
