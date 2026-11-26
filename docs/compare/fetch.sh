#!/bin/bash
# Забирает результаты замеров с сервера с V100 (ssh-алиас v100t, дерево ~/cmp) в docs/data/compare.
cd "$(dirname "$0")/../.."
mkdir -p docs/data/compare
ssh -o BatchMode=yes v100t 'cd ~/cmp/docs/data/compare && tar -cf - *.jsonl' | tar -x -C docs/data/compare
wc -l docs/data/compare/*.jsonl
