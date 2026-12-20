#!/bin/bash
# Reproduces every new experiment of the paper (about 2.5 h on 2 CPU cores, no GPU needed).
set -e
cd "$(dirname "$0")"
EP=6; LR=1e-3; BS=32
[ -f ../data/train.npz ] || python3 make_data.py ../data
run() { [ -f ../runs/$1_s$2.pt ] || python3 train.py $1 $2 $EP $LR $BS >> ../runs/train.log 2>&1; }
mkdir -p ../runs ../results
run crnn_raw 0; run proposed 0; run crnn_hc 0
for a in abl_noenh abl_nofreq abl_nocol abl_noedge abl_noca abl_gru abl_std; do run $a 0; done
for s in 1 2; do run crnn_raw $s; run crnn_hc $s; run proposed $s; done
python3 evaluate.py
[ -f ../runs/tesseract.json ] || python3 baselines_tesseract.py
[ -f ../runs/latency.json ] || python3 latency.py
python3 analyse.py
python3 figures.py
