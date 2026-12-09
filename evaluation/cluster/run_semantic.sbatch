#!/bin/bash
#SBATCH --job-name=ppp_sem
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --output=logs/ppp_sem_%j.out
#SBATCH --error=logs/ppp_sem_%j.err
# One heavy metric of evaluation/semantic_metrics.py on one A100, caches only (no tables). From the
# repository root, after evaluation/cluster/setup_semantic.sh, with SBATCH_ACCOUNT set:
#   sbatch --export=ALL,METRIC=summac_json,RUNS_DIR=runs/benchmark_v031 evaluation/cluster/run_semantic.sbatch
# METRIC: summac_paper | align_json | summac_json | align_paper, or gold (every gold metric: bleurt sbert
# simcse scibert bartscore align_gold summac_gold kpc idf_bertscore). OUT_DIR (default <RUNS_DIR>/semantic)
# receives cache_<METRIC>.jsonl (cache_<METRIC>_entcon.jsonl for SummaC); a resubmitted job resumes from it. Copy the caches next to the
# others on the PC and run semantic_metrics.py there with every metric: the tables come from the caches.
cd "$SLURM_SUBMIT_DIR"
METRIC="${METRIC:?set METRIC=summac_paper|align_json|summac_json|align_paper|gold}"
METRICS="$METRIC"
[ "$METRIC" = gold ] && METRICS="bleurt sbert simcse scibert bartscore align_gold summac_gold kpc idf_bertscore"
RUNS_DIR="${RUNS_DIR:?set RUNS_DIR (answers CSVs and B1 JSONs)}"
OUT_DIR="${OUT_DIR:-$RUNS_DIR/semantic}"
WORK_DIR="${WORK:?}"
set +u; module purge; module load gcc/12.2.0; set -u
export HF_HOME="${HF_HOME_SEMANTIC:-$WORK_DIR/.cache/hf_semantic}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NLTK_DATA="$WORK_DIR/.cache/nltk_data" ALIGNSCORE_CKPT="$WORK_DIR/models/alignscore/AlignScore-large.ckpt"
export USE_TF=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p logs "$OUT_DIR"
source common/energy/energy.sh   # GPU energy + CodeCarbon CO2 in energy_logs/<job id> (ENERGY=0: off)
energy_start "ppp_sem_${METRIC}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "[~] $(date +%H:%M) $METRIC on $RUNS_DIR -> $OUT_DIR"
"${SEMANTIC_VENV:-$WORK_DIR/venv_semantic}/bin/python" evaluation/semantic_metrics.py --runs-dir "$RUNS_DIR" \
    --out-dir "$OUT_DIR" --metrics $METRICS --batch-size "${BATCH_SIZE:-32}" --cache-only
echo "[+] $(date +%H:%M) done:"; wc -l "$OUT_DIR"/cache_*.jsonl
