#!/bin/bash
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --mem=4G
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -s run.py >results.log
python -s controls.py >controls.log
if [ -f ../data/pose_windows.npz ]; then
 (cd .. && python -s lab/raw.py --cached >lab/pose.log && python -s lab/parts.py && python -s lab/acquire.py >lab/acquisition.log)
fi
python -s build.py
