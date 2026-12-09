#!/bin/bash
#SBATCH --job-name=ppp_bs
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=logs/ppp_bs_%j.out
#SBATCH --error=logs/ppp_bs_%j.err
# evaluation/bertscore_analysis.py on several runs directories, with one domain scale common to all of
# them: a first pass per directory (its own calibration.csv), then a second pass per directory with
# --references = every calibration.csv. From the repository root, after evaluation/cluster/setup_semantic.sh:
#   sbatch --export=ALL,RUNS_DIRS="runs/benchmark_v031 runs/pdf" evaluation/cluster/run_bertscore.sbatch
# Outputs in <runs dir>/bertscore/ (scores_<encoder>/ caches evaluate_v3.py: a resubmitted job reuses it).
cd "$SLURM_SUBMIT_DIR"
RUNS_DIRS="${RUNS_DIRS:?set RUNS_DIRS (space-separated runs directories)}"
WORK_DIR="${WORK:?}"
set +u; module purge; module load gcc/12.2.0; set -u
export HF_HOME="${HF_HOME_SEMANTIC:-$WORK_DIR/.cache/hf_semantic}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export USE_TF=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY="${SEMANTIC_VENV:-$WORK_DIR/venv_semantic}/bin/python"
mkdir -p logs
source common/energy/energy.sh   # GPU energy + CodeCarbon CO2 in energy_logs/<job id> (ENERGY=0: off)
energy_start "ppp_bs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
REFS=""
for d in $RUNS_DIRS; do
    echo "[~] $(date +%H:%M) pass 1 (own calibration): $d"
    "$PY" evaluation/bertscore_analysis.py --runs-dir "$d" --batch-size "${BATCH_SIZE:-16}" || exit 1
    REFS="$REFS $d/bertscore/calibration.csv"
done
for d in $RUNS_DIRS; do
    echo "[~] $(date +%H:%M) pass 2 (common scale from$REFS): $d"
    "$PY" evaluation/bertscore_analysis.py --runs-dir "$d" --batch-size "${BATCH_SIZE:-16}" --references $REFS || exit 1
done
echo "[+] $(date +%H:%M) done"
