#!/bin/bash
i=$1; s=$2; p=$3; cd /mnt/user-data/outputs/paper/exp/perm
/tmp/b2/gpu-pdhg ${i}_s$s.bin --precision $p --tol 1e-8 --max-iter 300000 --csv ${i}_s${s}_$p.csv --json > ${i}_s${s}_$p.json
