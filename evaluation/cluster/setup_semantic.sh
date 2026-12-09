#!/bin/bash
# One-time setup, on a Leonardo LOGIN node (compute nodes have no internet), of what
# evaluation/semantic_metrics.py (every metric) and evaluation/bertscore_analysis.py need: their own
# venv, the models and the data files. From the repository root:
#   bash evaluation/cluster/setup_semantic.sh
# Rerunning only repeats the checks. Everything goes under $WORK (about 25 GB).
set -euo pipefail
WORK_DIR="${WORK:?WORK is not set (it is on Leonardo)}"
VENV="${SEMANTIC_VENV:-$WORK_DIR/venv_semantic}"
export HF_HOME="${HF_HOME_SEMANTIC:-$WORK_DIR/.cache/hf_semantic}"
CKPT_DIR="$WORK_DIR/models/alignscore"
export NLTK_DATA="$WORK_DIR/.cache/nltk_data"

set +u; module purge; module load gcc/12.2.0; set -u
# The Python 3.11 that $WORK/venv_vllm was built from (as common/energy/setup_venv_energy.sh).
BASE="$("$WORK_DIR/venv_vllm/bin/python" -c 'import sys, os; print(os.path.join(sys.base_prefix, "bin", "python3"))')"
echo "[~] Base interpreter: $BASE ($("$BASE" --version))"
[ -d "$VENV" ] || "$BASE" -m venv "$VENV"
"$VENV/bin/pip" install -q -U pip
# torch 2.5.1 + cu121: runs on the nodes' CUDA 12.2 driver.
"$VENV/bin/pip" install -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
"$VENV/bin/pip" install -q -r requirements-semantic.txt pylatexenc
# AlignScore pins torch<2 and pytorch_lightning<2, SummaC an old huggingface-hub: installed without
# their dependency pins (tested with the versions above).
"$VENV/bin/pip" install -q --no-deps "git+https://github.com/yuh-zha/AlignScore.git" summac==0.0.4 \
    "git+https://github.com/lucadiliello/bleurt-pytorch.git"
"$VENV/bin/pip" install -q "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
"$VENV/bin/python" -c "import nltk; [nltk.download(p, download_dir='$NLTK_DATA', quiet=True) for p in ('punkt', 'punkt_tab')]"

# Models of the paper/JSON metrics: AlignScore-large (roberta-large + checkpoint), SummaC's vitc NLI
# (huggingface-hub <= 0.28 here, so huggingface-cli, not hf).
for repo in roberta-large tals/albert-xlarge-vitaminc-mnli; do
    "$VENV/bin/huggingface-cli" download "$repo" --include "*.json" "*.txt" "*.model" "pytorch_model.bin" > /dev/null && echo "[+] $repo"
done
# Models of the gold metrics (BLEURT, SBERT, SimCSE, SciBERT, BARTScore) and of BERTScore (roberta-large
# above, deberta-xlarge-mnli): PyTorch weights only.
for repo in lucadiliello/BLEURT-20 sentence-transformers/all-mpnet-base-v2 princeton-nlp/sup-simcse-roberta-large \
            allenai/scibert_scivocab_uncased facebook/bart-large-cnn microsoft/deberta-xlarge-mnli; do
    "$VENV/bin/huggingface-cli" download "$repo" --exclude "*.h5" "*.msgpack" "*.ot" "*.onnx" "onnx/*" "openvino/*" \
        "tf_model*" "flax_model*" "*.tflite" "coreml/*" > /dev/null && echo "[+] $repo"
done
mkdir -p "$CKPT_DIR"
CKPT="$CKPT_DIR/AlignScore-large.ckpt"
SIZE=4895673790   # bytes; sha256 ff4336312b377edcbcdad5694a2d09d73dc4225422c0422d810aa7e78485e32d
until [ -f "$CKPT" ] && [ "$(stat -c %s "$CKPT")" -ge "$SIZE" ]; do
    curl -sL -C - -o "$CKPT" https://huggingface.co/yzha/AlignScore/resolve/main/AlignScore-large.ckpt || sleep 10
done
echo "ff4336312b377edcbcdad5694a2d09d73dc4225422c0422d810aa7e78485e32d  $CKPT" | sha256sum -c -

HF_HUB_OFFLINE=1 USE_TF=0 ALIGNSCORE_CKPT="$CKPT" "$VENV/bin/python" -c "
from alignscore import AlignScore; from summac.model_summac import SummaCZS
from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('tals/albert-xlarge-vitaminc-mnli')
import bert_score, pylatexenc, bleurt_pytorch, sentence_transformers
for m in ('princeton-nlp/sup-simcse-roberta-large', 'allenai/scibert_scivocab_uncased',
          'facebook/bart-large-cnn', 'microsoft/deberta-xlarge-mnli', 'roberta-large'):
    AutoTokenizer.from_pretrained(m)
bleurt_pytorch.BleurtTokenizer.from_pretrained('lucadiliello/BLEURT-20')   # its own tokenizer, not AutoTokenizer
print('[+] imports and offline models OK')"
echo "[+] Done: venv $VENV, HF cache $HF_HOME, AlignScore $CKPT, NLTK $NLTK_DATA"
