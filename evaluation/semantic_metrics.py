"""Semantic metrics beyond BERTScore: answers against the gold answer, answers and JSONs against the paper.

Against the gold answer (short and open answers, every run of --runs-dir):
  bleurt     BLEURT-20 (PyTorch port lucadiliello/BLEURT-20), trained on human ratings
  sbert      cosine of Sentence-BERT embeddings (sentence-transformers/all-mpnet-base-v2)
  simcse     cosine of SimCSE embeddings (princeton-nlp/sup-simcse-roberta-large)
  scibert    BERTScore P/R/F with SciBERT (allenai/scibert_scivocab_uncased, layer 8): no published
             baseline, read it against the calibration table
  bartscore  BARTScore with facebook/bart-large-cnn: mean log-likelihood per token; P = answer given
             gold, R = gold given answer, F = (P + R) / 2 as in the BARTScore paper (scores <= 0)
  align_gold AlignScore-large: R = the gold is supported by the answer, P = the answer is supported
             by the gold (0-1)
  summac_gold SummaC-ZS (vitc NLI, -1..1), same two directions as align_gold
  kpc        key-point correctness (AlignScore-large 3-way NLI head): kpc_cov = share of the gold's key
             points stated by the answer, kpc_contra = strongest contradiction between answer and gold
             (negations, wrong values; lower is better), kpc = kpc_cov * (1 - kpc_contra). Length and
             wording do not count, only what is said
  idf_bertscore BERTScore roberta-large with IDF weights from the sentences of the papers (rare,
             technical words weigh more than discourse); not rescaled. Its cache assumes the same papers
Against the paper (faithfulness: is the answer, or the JSON, supported by the paper's text?):
  align_paper  AlignScore-large, context = full PDF text, claim = the answer
  summac_paper SummaC-ZS terms, document = full PDF text (every sentence), summary = the answer:
               summac_paper_ent (main: mean over the answer's sentences of the max P(entail) over the
               paper's sentences), summac_paper_con (same with P(contradict)), summac_paper_zs = ent - con
               (SummaC-ZS proper: on a whole paper the max contradiction is high by chance)
  align_json   AlignScore-large of every passage of each B1 JSON (json_semantic.passages) against the
               paper: mean over passages, and share of passages below 0.5 (unsupported)
  summac_json  summac_json_ent/_con/_zs of the same passages against the paper: means, and share of
               passages with ent below 0.5
References of the paper/JSON metrics (calibration_paper.csv, by question type): the gold answer against
its own paper (what a correct answer reaches: long contexts favour AlignScore/SummaC, which keep the
best-matching passage) and --n-other-paper answers, or B1 passages, against another paper (what an
unrelated text gets). Read the answers between the two.
Abstentions are flagged as in bertscore_analysis.py and kept apart in the summary.
Naming: *_gold compares the answer with the gold answer (R = the gold is contained in the answer, P =
the answer is contained in the gold); *_paper and *_json compare the answer or the JSON with the paper
(faithfulness: is it supported by the paper?).

Models load only when something is not cached yet, so a run with every metric is fast once the caches
exist. --cache-only fills the caches and writes no table: on a cluster, one job per heavy metric
(summac_paper, align_json, summac_json), then one run with every metric where the caches are.

Normalized scale (<column>_n, next to the raw value): (x - floor) / (ceiling - floor), by question
type. Gold metrics: ceiling = the gold against itself, floor = an answer against another paper's gold;
key-point coverage (kpc_cov, kpc): ceiling = the theoretical 1, since the gold does not cover all of
its own key points. Paper/JSON metrics: ceiling = the theoretical best (1),
since the gold against its own paper is not a ceiling (answers copy the paper more closely than the
gold: values above 1); floor = an answer, or a B1 passage, against another paper. So 1 = as good as
it gets, 0 = as an unrelated text. Contradictions (kpc_contra, summac_paper_con,
summac_json_con) stay raw P(contradiction), lower is better: an unrelated text is neutral while a
wrong answer on the same topic contradicts, so another paper is no floor. Not clipped (below 0:
worse than an unrelated text). Affine per metric and type, so rankings, correlations and CI
signs do not change. JSON passages: <column>_n_mean. A type whose ceiling is not better than its
floor gets no normalized value (check h). --references: the calibration files of every run, pooled
(weighted by their number of items), so that all models share one ceiling and one floor; the values
used are in references.csv.
Outputs in <runs-dir>/semantic/: answers.csv (one row per answer), summary.csv, paired_deltas.csv
(B/C - A, same reader and config, 95% bootstrap CI over papers), calibration.csv (per metric and
question type: gold against itself, answers, answers against the gold of another paper), calibration_paper.csv,
json_faithfulness.csv and json_summary.csv, verification.txt; cache_<metric>.jsonl makes reruns fast.
Runs in its own environment (AlignScore pins old libraries; see requirements-semantic.txt):
  USE_TF=0 ~/miniconda3/envs/ppp_metrics/bin/python evaluation/semantic_metrics.py --runs-dir runs/pdf
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import os
import random
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bertscore_analysis import QTYPES, bootstrap, comparisons, groups, is_abstention, label, normalize_text, paper_macro, per_question  # noqa: E402
from common import describe, model_order, pooled_references, read_csv, write_csv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD_METRICS = ["bleurt", "sbert", "simcse", "scibert", "bartscore", "align_gold", "summac_gold", "kpc", "idf_bertscore"]
PAPER_METRICS = ["align_paper", "summac_paper"]
JSON_METRICS = ["align_json", "summac_json"]
ALL_METRICS = GOLD_METRICS + PAPER_METRICS + JSON_METRICS
COLUMNS = {"bleurt": ["bleurt"], "sbert": ["sbert"], "simcse": ["simcse"],
           "scibert": ["scibert_P", "scibert_R", "scibert_F"], "bartscore": ["bart_P", "bart_R", "bart_F"],
           "align_gold": ["align_gold_P", "align_gold_R"], "summac_gold": ["summac_gold_P", "summac_gold_R"],
           "kpc": ["kpc_cov", "kpc_contra", "kpc"], "idf_bertscore": ["idf_P", "idf_R", "idf_F"],
           "align_paper": ["align_paper"], "summac_paper": ["summac_paper_ent", "summac_paper_con", "summac_paper_zs"],
           "align_json": ["align_json"], "summac_json": ["summac_json_ent", "summac_json_con", "summac_json_zs"]}
LOWER_IS_BETTER = {"kpc_contra", "summac_paper_con", "summac_json_con"}
# Contradictions stay raw P(contradiction) (0-1, lower is better): an unrelated text is neutral while a wrong
# answer on the same topic contradicts, so "another paper" is not a floor and no min-max scale is defined.
RAW_ONLY = LOWER_IS_BETTER
# Coverage columns: ceiling = the theoretical 1. The gold against itself does not cover all of its own key
# points, so answers could score above that ceiling.
FULL_CEILING = {"kpc_cov", "kpc"}
ALIGN_CKPT = os.environ.get("ALIGNSCORE_CKPT", os.path.expanduser("~/.cache/alignscore/AlignScore-large.ckpt"))


def paper_inputs_module():
    """common/paper_inputs.py by path (evaluation/common.py shadows the common package)."""
    spec = importlib.util.spec_from_file_location("ppp_paper_inputs", os.path.join(ROOT, "common", "paper_inputs.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def json_semantic_module():
    spec = importlib.util.spec_from_file_location("ppp_json_semantic", os.path.join(ROOT, "evaluation", "json_semantic.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- scorers
# Each scorer: fn(pairs) -> list of tuples, one per (candidate, reference) pair, in COLUMNS order.

def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _free():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Lazy:
    """A scorer built on its first call: nothing is loaded when every value is in the cache."""
    def __init__(self, factory):
        self.factory, self.obj = factory, None

    def __call__(self, *args):
        if self.obj is None:
            self.obj = self.factory()
        return self.obj(*args)


def bleurt_scorer(batch_size):
    import torch
    from bleurt_pytorch import BleurtForSequenceClassification, BleurtTokenizer
    name = "lucadiliello/BLEURT-20"
    tok, model = BleurtTokenizer.from_pretrained(name), BleurtForSequenceClassification.from_pretrained(name).to(_device()).eval()

    def fn(pairs):
        out = []
        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                c, r = zip(*pairs[i:i + batch_size])
                enc = tok(list(r), list(c), padding="longest", truncation=True, max_length=512, return_tensors="pt").to(model.device)
                out += [(float(v),) for v in model(**enc).logits.flatten()]
        return out
    return fn


def embedding_scorer(kind, batch_size):
    import torch
    if kind == "sbert":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=_device())
        embed = lambda texts: model.encode(texts, batch_size=batch_size, convert_to_tensor=True, normalize_embeddings=True)
    else:
        from transformers import AutoModel, AutoTokenizer
        name = "princeton-nlp/sup-simcse-roberta-large"
        tok, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(_device()).eval()

        def embed(texts):
            vecs = []
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    enc = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=512, return_tensors="pt").to(model.device)
                    vecs.append(torch.nn.functional.normalize(model(**enc).pooler_output, dim=-1))   # SimCSE uses the pooler
            return torch.cat(vecs)

    def fn(pairs):
        c, r = zip(*pairs)
        return [(float(v),) for v in (embed(list(c)) * embed(list(r))).sum(-1)]
    return fn


def scibert_scorer(batch_size):
    from bert_score import BERTScorer
    s = BERTScorer(model_type="allenai/scibert_scivocab_uncased", num_layers=8, batch_size=batch_size)

    def fn(pairs):
        c, r = zip(*pairs)
        P, R, F = s.score(list(c), list(r), batch_size=batch_size)
        return [(float(p), float(q), float(f)) for p, q, f in zip(P, R, F)]
    return fn


def idf_bertscore_scorer(batch_size, idf_sents):
    """BERTScore (roberta-large, layer 17 as bert_score's default) with IDF weights from the sentences of the
    papers: words frequent in the papers (function words, discourse) weigh little, rare terms a lot. No
    rescaling (the published baselines are without IDF). Both texts LaTeX/markdown-normalized."""
    from bert_score import BERTScorer
    s = BERTScorer(model_type="roberta-large", lang="en", idf=True, idf_sents=idf_sents, batch_size=batch_size)

    def fn(pairs):
        c, r = zip(*pairs)
        P, R, F = s.score([normalize_text(x) for x in c], [normalize_text(x) for x in r], batch_size=batch_size)
        return [(float(p), float(q), float(f)) for p, q, f in zip(P, R, F)]
    return fn


def kpc_scorer(batch_size, kps_of):
    """Key-point correctness with the 3-way NLI head of AlignScore-large (probabilities [aligned, neutral,
    contradiction]; order checked on negated sentences). For an answer and the gold of its question:
      kpc_cov    mean over the gold's key points of P(aligned | premise = answer): how much of the gold's
                 content the answer states, whatever the wording and however long the answer is
      kpc_contra max of P(contradiction) over the answer's sentences against the gold answer and over the
                 key points against the answer: a negation or a wrong value counts once, extra correct or
                 neutral sentences do not count
      kpc        kpc_cov * (1 - kpc_contra)
    Negations and wrong entities get P(contradiction) ~1, but on these answers the head also gives high
    values to statements that are only different or more specific than the gold (checked on examples):
    read kpc_contra and kpc against the human review. Texts LaTeX/markdown-normalized; answers fit the 512 tokens of the model (sentences from nltk)."""
    from alignscore import AlignScore
    from nltk.tokenize import sent_tokenize
    if not os.path.exists(ALIGN_CKPT):
        raise SystemExit(f"AlignScore checkpoint missing: {ALIGN_CKPT} (see requirements-semantic.txt)")
    model = AlignScore(model="roberta-large", batch_size=batch_size, device=_device(), ckpt_path=ALIGN_CKPT,
                       evaluation_mode="nli_sp", verbose=False).model

    def fn(pairs):
        prem, hyp, spans = [], [], []
        for cand, ref in pairs:
            ans, g = normalize_text(cand) or ".", normalize_text(ref)
            kps = [normalize_text(k) for k in kps_of[ref]]
            sents = sent_tokenize(ans) or [ans]
            spans.append((len(prem), len(kps), len(sents)))
            prem += [ans] * len(kps) + [g] * len(sents)
            hyp += kps + sents
        tri = model.inference(prem, hyp)[2].tolist()
        out = []
        for start, nk, ns in spans:
            kp, se = tri[start:start + nk], tri[start + nk:start + nk + ns]
            cov = statistics.mean(t[0] for t in kp)
            contra = max(t[2] for t in kp + se)
            out.append((cov, contra, cov * (1 - contra)))
        return out
    return fn


def bart_scorer(batch_size):
    """BARTScore as in the authors' BARTScorer: mean log-likelihood of the target tokens."""
    import torch
    from transformers import BartForConditionalGeneration, BartTokenizer
    name = "facebook/bart-large-cnn"
    tok, model = BartTokenizer.from_pretrained(name), BartForConditionalGeneration.from_pretrained(name).to(_device()).eval()
    nll = torch.nn.NLLLoss(reduction="none", ignore_index=model.config.pad_token_id)
    lsm = torch.nn.LogSoftmax(dim=1)

    def loglik(srcs, tgts):
        out = []
        with torch.no_grad():
            for i in range(0, len(srcs), batch_size):
                s = tok(srcs[i:i + batch_size], max_length=1024, truncation=True, padding=True, return_tensors="pt").to(model.device)
                t = tok(tgts[i:i + batch_size], max_length=1024, truncation=True, padding=True, return_tensors="pt").to(model.device)
                logits = model(input_ids=s["input_ids"], attention_mask=s["attention_mask"], labels=t["input_ids"]).logits
                loss = nll(lsm(logits.view(-1, model.config.vocab_size)), t["input_ids"].view(-1)).view(t["input_ids"].shape[0], -1)
                out += (-(loss.sum(dim=1) / t["attention_mask"].sum(dim=1))).tolist()
        return out

    def fn(pairs):
        c, r = map(list, zip(*pairs))
        p, q = loglik(r, c), loglik(c, r)   # P: answer given gold; R: gold given answer
        return [(a, b, (a + b) / 2) for a, b in zip(p, q)]
    fn.loglik = loglik
    return fn


def align_scorer(batch_size):
    from alignscore import AlignScore
    if not os.path.exists(ALIGN_CKPT):
        raise SystemExit(f"AlignScore checkpoint missing: {ALIGN_CKPT} (see requirements-semantic.txt)")
    s = AlignScore(model="roberta-large", batch_size=batch_size, device=_device(), ckpt_path=ALIGN_CKPT,
                   evaluation_mode="nli_sp", verbose=False)
    return lambda contexts, claims: [float(v) for v in s.score(contexts=contexts, claims=claims)]


def summac_scorer():
    """SummaC-ZS (vitc NLI): per sentence of the summary, max over the document's sentences of
    P(entail) - P(contradict), then mean (-1..1). Not SummaC-Conv: its histogram features were trained
    on documents cut to 100 sentences, a paper has several hundred. SummaCImager also cuts the
    document to max_doc_sents (default 100): raised so that the whole paper is read."""
    from summac.model_summac import SummaCZS
    s = SummaCZS(model_name="vitc", granularity="sentence", op1="max", op2="mean", use_ent=True, use_con=True,
                 imager_load_cache=False, use_cache=False, max_doc_sents=100000, device=_device())
    return lambda docs, summaries: [float(v) for v in s.score(docs, summaries)["scores"]]


def summac_entcon_scorer():
    """SummaC-ZS against a whole paper, its two terms kept apart: ent = mean over the summary's sentences
    of the max over the paper's sentences of P(entail), con = the same with P(contradict), zs = ent - con
    (= SummaCZS.score with the settings of summac_scorer). Against several hundred sentences the max of
    P(contradict) is high by chance (the gold answer scores zs < 0 against its own paper): ent is the
    main value, con and zs are kept for comparison."""
    from summac.model_summac import SummaCZS
    s = SummaCZS(model_name="vitc", granularity="sentence", op1="max", op2="mean", use_ent=True, use_con=True,
                 imager_load_cache=False, use_cache=False, max_doc_sents=100000, device=_device())

    def fn(docs, summaries):
        out = []
        for im in s.imager.build_images(docs, summaries):
            ent, con = float(im[0].max(axis=0).mean()), float(im[1].max(axis=0).mean())
            out.append((ent, con, ent - con))
        return out
    return fn


def paper_scorer(metric, batch_size):
    """fn(items of (paper text, claim)) -> tuples in COLUMNS[metric] order; the model loads on first use."""
    if metric.startswith("align"):
        base = Lazy(lambda: align_scorer(batch_size))
        return lambda its: [(v,) for v in base([d for d, _ in its], [c for _, c in its])]
    base = Lazy(summac_entcon_scorer)
    return lambda its: base([d for d, _ in its], [c for _, c in its])


def cache_path(out_dir, metric):
    """SummaC paper/JSON caches hold (ent, con, zs): a new name, so that caches of the earlier zs-only
    version are never mixed in."""
    return os.path.join(out_dir, f"cache_{metric}{'_entcon' if metric in ('summac_paper', 'summac_json') else ''}.jsonl")


# ---------------------------------------------------------------- cache
class Cache:
    def __init__(self, path):
        self.path, self.data = path, {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    k, v = json.loads(line)
                    self.data[k] = v

    @staticmethod
    def key(*texts):
        return hashlib.sha1("\x1f".join(texts).encode("utf-8")).hexdigest()

    def run(self, items, fn, chunk=256):
        """items: [tuple of texts]; fn(list of tuples) -> list of values. Only new items are scored."""
        keys = [self.key(*it) for it in items]
        todo = list(dict.fromkeys(k for k in keys if k not in self.data))
        by_key = dict(zip(keys, items))
        with open(self.path, "a", encoding="utf-8") as f:
            for i in range(0, len(todo), chunk):
                part = todo[i:i + chunk]
                for k, v in zip(part, fn([by_key[k] for k in part])):
                    self.data[k] = v
                    f.write(json.dumps([k, v]) + "\n")
                f.flush()   # Lustre's block size makes the default buffer several MB: a timed-out job would lose it
                print(f"      {min(i + chunk, len(todo))}/{len(todo)}", end="\r", flush=True)
        if todo:
            print()
        return [self.data[k] for k in keys]


# ---------------------------------------------------------------- data
def load_answers(runs_dir, benchmark_dir):
    questions = {r["question_id"]: r for r in read_csv(os.path.join(benchmark_dir, "01_questions_for_models", "questions_public.csv"))}
    gold = {r["question_id"]: r["gold_answer"] for r in read_csv(os.path.join(benchmark_dir, "02_private_answer_key", "answer_key_private.csv"))}
    rows = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*.csv"))):
        meta = None if path.endswith(".evidence_fields.csv") else describe(path)
        if not meta:
            continue
        for r in read_csv(path):
            q = questions.get(r["question_id"])
            if not q or q["question_type"] not in QTYPES:
                continue
            rows.append({**meta, "question_id": r["question_id"], "arxiv_id": q["arxiv_id"], "question_type": q["question_type"],
                         "abstained": int(is_abstention(r["model_answer"])), "answer": r["model_answer"].strip()})
    return rows, gold, questions


def paper_texts(pdf_dir, arxiv_ids):
    pi = paper_inputs_module()
    src = pi.find_sources("pdf", pdf_dir, "")
    missing = sorted(set(arxiv_ids) - set(src))
    if missing:
        raise SystemExit(f"No PDF in {pdf_dir} for {', '.join(missing)}")
    return {a: pi.pdf_text(src[a]) for a in arxiv_ids}


def load_jsons(runs_dir):
    """[(model, config, seed, arxiv_id, parsed JSON)] of every B1 JSON of runs_dir."""
    js = json_semantic_module()
    out = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*_B1.jsonl"))):
        m = js.NAME_B1.match(os.path.basename(path)[:-6])
        if not m:
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                content = rec["messages"][-1]["content"]
                a = js.ARXIV_RE.search(os.path.basename(rec["source_file"]))
                out.append((m["model"], m["config"], int(m["seed"]), a.group(1), json.loads(content)))
    return out, js.passages


# ---------------------------------------------------------------- scoring
def score_gold(metric, rows, gold, cache, batch_size, extra_pairs=(), kps_of=None, idf_sents=None):
    """Values of metric for each row (answer vs gold) and for extra (candidate, reference) pairs.
    kps_of: gold text -> key points (kpc); idf_sents: sentences of the papers (idf_bertscore)."""
    pairs = [(r["answer"] or ".", gold[r["question_id"]]) for r in rows] + list(extra_pairs)
    if metric in ("align_gold", "summac_gold"):
        base = Lazy(lambda: align_scorer(batch_size) if metric == "align_gold" else summac_scorer())
        # P: claim = answer, context = gold; R: claim = gold, context = answer.
        fn = lambda items: [tuple(x) for x in zip(base([r for _, r in items], [c for c, _ in items]),
                                                    base([c for c, _ in items], [r for _, r in items]))]
    else:
        fn = Lazy({"bleurt": lambda: bleurt_scorer(batch_size), "sbert": lambda: embedding_scorer("sbert", batch_size),
                   "simcse": lambda: embedding_scorer("simcse", batch_size), "scibert": lambda: scibert_scorer(batch_size),
                   "bartscore": lambda: bart_scorer(batch_size), "kpc": lambda: kpc_scorer(batch_size, kps_of),
                   "idf_bertscore": lambda: idf_bertscore_scorer(batch_size, idf_sents())}[metric])
    vals = cache.run(pairs, fn)
    _free()
    return vals[:len(rows)], vals[len(rows):], fn


def score_paper(metric, rows, papers, cache, batch_size, extra_items=()):
    """Values (tuples, COLUMNS order) of metric for each row (answer vs its paper) and for extra
    (paper text, claim) items."""
    items = [(papers[r["arxiv_id"]], r["answer"] or ".") for r in rows] + list(extra_items)
    vals = cache.run(items, paper_scorer(metric, batch_size), chunk=32)
    _free()
    return vals[:len(rows)], vals[len(rows):]


def paper_controls(rows, gold, papers, n, seed):
    """Reference items of the paper metrics, by question type: the gold answer against its own paper
    (what a correct answer can reach) and answers against another paper (what an unrelated text gets).
    Own random generator, so that every run (cluster or PC, any --metrics) draws the same pairs."""
    rng = random.Random(seed)
    golds = sorted({(r["question_id"], r["arxiv_id"], r["question_type"]) for r in rows})
    ceiling = [(t, (papers[a], gold[q])) for q, a, t in golds]
    answered = [r for r in rows if not r["abstained"]]
    others = sorted(papers)
    floor = [(r["question_type"], (papers[rng.choice([a for a in others if a != r["arxiv_id"]])], r["answer"]))
             for r in rng.sample(answered, min(n, len(answered)))]
    return ceiling, floor


def control_rows(metric, kind, own, ceiling, floor, ceil_vals, floor_vals):
    """Calibration rows of a paper metric, overall and by kind (question type, or "json passage").
    own: [(kind, value)]; ceiling, floor: [(kind, item)] with their values in ceil_vals, floor_vals."""
    ceiling = [(kk, v) for (kk, _), v in zip(ceiling, ceil_vals)]
    floor = [(kk, v) for (kk, _), v in zip(floor, floor_vals)]
    out = []
    for k in [None] + sorted({k for k, _ in own}):
        pick = lambda pairs: [v for kk, v in pairs if k is None or kk == k]
        o, c, f = pick(own), pick(ceiling), pick(floor)
        out.append({"metric": metric, "subset": k or "all", "gold_vs_paper": round(statistics.mean(c), 4) if c else "",
                    f"{kind}_vs_paper": round(statistics.mean(o), 4),
                    f"{kind}_vs_other_paper": round(statistics.mean(f), 4) if f else "",
                    "n_gold": len(c), f"n_{kind}": len(o), "n_other_paper": len(f)})
    return out


def normalizer(metric, ceil, floor):
    """x -> (x - floor) / (ceil - floor), or None when the ceiling is not better than the floor."""
    if ceil is None or floor is None or (ceil >= floor if metric in LOWER_IS_BETTER else ceil <= floor):
        return None
    return lambda x: (x - floor) / (ceil - floor)


def add_normalized(rows, col, refs, checks, where, used):
    """rows[i][col + "_n"] from refs = {question type: (ceiling, floor)}; one check line per type,
    one row of references.csv (used) per type."""
    for t, (c, f) in sorted(refs.items()):
        if col in RAW_ONLY:
            used.append({"metric": col, "subset": t, "ceiling": "", "floor": "", "normalized": 0})
            checks.append(f"(h) {col} {where}, {t}: raw P(contradiction), not normalized")
            continue
        fn = normalizer(col, c, f)
        used.append({"metric": col, "subset": t, "ceiling": c if c is None else round(c, 4),
                     "floor": f if f is None else round(f, 4), "normalized": int(bool(fn))})
        checks.append(f"(h) {col} {where}, {t}: ceiling {c if c is None else round(c, 4)} vs floor {f if f is None else round(f, 4)} -> "
                      f"{'OK' if fn else 'WARN (ceiling not better than floor: not normalized)'}")
        for r in rows:
            if r["question_type"] == t and r.get(col) is not None:
                r[col + "_n"] = fn(r[col]) if fn else None


# ---------------------------------------------------------------- analysis
def summarise(rows, cols, n_boot, seed):
    q_paper = {r["question_id"]: r["arxiv_id"] for r in rows}
    g = groups(rows)
    summary, paired = [], []
    for key in sorted(g, key=lambda k: (model_order(k[1]), k[3], k[0], model_order(k[2]), k[4] != "short_answer")):
        rs = g[key]
        name, config, cond, qt = label(key)
        item = {"reader": name, "config": config, "condition": cond, "question_type": qt, "n_answers": len(rs),
                "n_papers": len({r["arxiv_id"] for r in rs}), "n_seeds": len({r["seed"] for r in rs}),
                "abstained": sum(r["abstained"] for r in rs)}
        for c in cols:
            pq = per_question([r for r in rs if r.get(c) is not None], c, True)
            item[c + "_answered"] = round(paper_macro(pq, q_paper)[0], 4) if pq else ""
        summary.append(item)
    for jkey, akey in comparisons(g):
        name, config, cond, qt = label(jkey)
        for c in cols:
            jq = per_question([r for r in g[jkey] if r.get(c) is not None], c, True)
            aq = per_question([r for r in g[akey] if r.get(c) is not None], c, True)
            qs = sorted(set(jq) & set(aq))
            if not qs:
                continue
            bp = defaultdict(list)
            for q in qs:
                bp[q_paper[q]].append((jq[q], aq[q]))
            dstat = lambda s: statistics.mean(statistics.mean(j - a for j, a in x) for x in s)
            lo, hi, _ = bootstrap(bp, dstat, n_boot, seed)
            paired.append({"reader": name, "config": config, "condition": cond, "question_type": qt, "metric": c,
                           "n_questions": len(qs), "n_papers": len(bp),
                           "json_mean": round(statistics.mean(statistics.mean(j for j, _ in x) for x in bp.values()), 4),
                           "pdf_mean": round(statistics.mean(statistics.mean(a for _, a in x) for x in bp.values()), 4),
                           "delta": round(dstat(list(bp.values())), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                           "excludes_0": int(lo > 0 or hi < 0)})
    return summary, paired


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-dir", default="runs/pdf")
    ap.add_argument("--benchmark-dir", default="benchmark/PhysicsPaperPilotEval_v0.3.2")
    ap.add_argument("--pdf-dir", default="papers/pdf")
    ap.add_argument("--out-dir", default=None, help="Default: <runs-dir>/semantic")
    ap.add_argument("--metrics", nargs="+", default=ALL_METRICS, choices=ALL_METRICS)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-mismatched", type=int, default=300, help="Answer/gold pairs of different papers for calibration")
    ap.add_argument("--n-other-paper", type=int, default=100,
                    help="Answers (and B1 passages) scored against another paper, as the floor of the paper metrics")
    ap.add_argument("--limit", type=int, default=None, help="Only the first N answers (tests)")
    ap.add_argument("--json-limit", type=int, default=None, help="Only the first N B1 JSONs (tests)")
    ap.add_argument("--cache-only", action="store_true", help="Fill the caches of --metrics, write no table")
    ap.add_argument("--references", nargs="+", default=None,
                    help="calibration.csv / calibration_paper.csv of every run: common ceiling and floor of the normalized scale")
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(args.runs_dir, "semantic")
    os.makedirs(out_dir, exist_ok=True)

    rows, gold, questions = load_answers(args.runs_dir, args.benchmark_dir)
    if args.limit:
        rows = rows[:args.limit]
    print(f"[~] {len(rows)} short/open answers from {args.runs_dir}")
    rng = random.Random(args.seed)
    answered = [r for r in rows if not r["abstained"]]
    mism, mism_t = [], []
    for r in rng.sample(answered, min(args.n_mismatched, len(answered))):
        other = [q for q in gold if questions[q]["arxiv_id"] != r["arxiv_id"] and questions[q]["question_type"] == r["question_type"]]
        mism.append((r["answer"], gold[rng.choice(other)]))
        mism_t.append(r["question_type"])
    golds = sorted({r["question_id"] for r in rows})
    identity = [(gold[q], gold[q]) for q in golds]
    identity_t = [questions[q]["question_type"] for q in golds]

    key = read_csv(os.path.join(args.benchmark_dir, "02_private_answer_key", "answer_key_private.csv"))
    key = [r for r in key if r["question_type"] in QTYPES]
    kps_of = {r["gold_answer"]: json.loads(r["key_points"]) for r in key}
    assert len(kps_of) == len(key), "two short/open questions with the same gold answer: key points ambiguous"

    def idf_sents():
        from nltk.tokenize import sent_tokenize
        texts = paper_texts(args.pdf_dir, sorted({q["arxiv_id"] for q in questions.values()}))
        return [x for t in texts.values() for x in sent_tokenize(t)]

    calib, checks, cols, used = [], [], [], []
    # Common references (--references): the same ceiling and floor for every run, pooled over the
    # calibration files given; without them, each run uses its own.
    common_refs = pooled_references(args.references) if args.references else {}
    # Paper/JSON metrics: the ceiling is the theoretical best (1, 0 for contradictions). The gold answer
    # against its own paper is not one: answers copy the paper more closely than the gold does.
    best = lambda col: 0.0 if col in LOWER_IS_BETTER else 1.0
    for metric in [m for m in args.metrics if m in GOLD_METRICS]:
        print(f"[~] {metric}")
        cache = Cache(os.path.join(out_dir, f"cache_{metric}.jsonl"))
        vals, extra, fn = score_gold(metric, rows, gold, cache, args.batch_size, mism + identity, kps_of, idf_sents)
        names = COLUMNS[metric]
        for r, v in zip(rows, vals):
            r.update(dict(zip(names, v)))
        cols += names
        ev_mism, ev_id = extra[:len(mism)], extra[len(mism):]
        for j, c in enumerate(names):
            refs = {}
            for t in [None] + sorted(set(identity_t)):
                ans = [r[c] for r in answered if t is None or r["question_type"] == t]
                ci = [v[j] for v, tt in zip(ev_id, identity_t) if t is None or tt == t]
                fl = [v[j] for v, tt in zip(ev_mism, mism_t) if t is None or tt == t]
                calib.append({"metric": c, "subset": t or "all", "gold_vs_itself": round(statistics.mean(ci), 4),
                              "answers_answered": round(statistics.mean(ans), 4) if ans else "",
                              "answers_vs_other_paper_gold": round(statistics.mean(fl), 4) if fl else "",
                              "n_gold": len(ci), "n_answers": len(ans), "n_mismatched": len(fl)})
                if t is not None:
                    refs[t] = common_refs.get((c, t), (statistics.mean(ci), statistics.mean(fl) if fl else None))
                    if c in FULL_CEILING:
                        refs[t] = (1.0, refs[t][1])
            add_normalized(rows, c, refs, checks, "vs gold", used)
        cols += [c if c in RAW_ONLY else c + "_n" for c in names]
        # Check: the gold scores better against itself than a mismatched pair, for every metric.
        ok = all((c["gold_vs_itself"] < c["answers_vs_other_paper_gold"]) if c["metric"] in LOWER_IS_BETTER
                 else (c["gold_vs_itself"] > c["answers_vs_other_paper_gold"]) for c in calib
                 if c["metric"] in names and c["subset"] == "all")
        checks.append(f"(a) {metric}: gold vs itself > answer vs another paper's gold -> {'OK' if ok else 'FAIL'}")
        if metric == "bartscore" and fn.obj is None:
            checks.append("(b) bartscore: every value from the cache, batched-vs-single check not redone")
        elif metric == "bartscore":
            # Check: batched scores equal one-at-a-time scores (padding does not leak into the mean).
            fn = fn.obj
            sample = rng.sample(rows, min(20, len(rows)))
            single = [fn.loglik([gold[r["question_id"]]], [r["answer"] or "."])[0] for r in sample]
            d = max(abs(s - r["bart_P"]) for s, r in zip(single, sample))
            checks.append(f"(b) bartscore: batched vs single P on {len(sample)} answers, max |diff| {d:.2e} -> {'OK' if d < 1e-3 else 'FAIL'}")

    if any(m in args.metrics for m in PAPER_METRICS + JSON_METRICS):
        papers = paper_texts(args.pdf_dir, sorted({r["arxiv_id"] for r in rows} | {q["arxiv_id"] for q in questions.values()}))
    paper_metrics = [m for m in args.metrics if m in PAPER_METRICS]
    if any(m in args.metrics for m in PAPER_METRICS + JSON_METRICS):
        ceiling, floor = paper_controls(rows, gold, papers, args.n_other_paper, args.seed)
    paper_calib = []
    for metric in paper_metrics:
        print(f"[~] {metric} (+ {len(ceiling)} gold answers and {len(floor)} answers against another paper)")
        vals, extra = score_paper(metric, rows, papers, Cache(cache_path(out_dir, metric)),
                                  args.batch_size, [it for _, it in ceiling + floor])
        names = COLUMNS[metric]
        for r, v in zip(rows, vals):
            r.update(dict(zip(names, v)))
        cols += names + [c + "_n" for c in names if c not in RAW_ONLY]
        for j, col in enumerate(names):
            own = [(r["question_type"], r[col]) for r in answered]
            rs = control_rows(col, "answers", own, ceiling, floor, [v[j] for v in extra[:len(ceiling)]],
                              [v[j] for v in extra[len(ceiling):]])
            paper_calib += rs
            blank = lambda v: None if v == "" else v
            add_normalized(rows, col, {x["subset"]: (best(col), common_refs.get((col, x["subset"]), (None, blank(x["answers_vs_other_paper"])))[1])
                                       for x in rs if x["subset"] != "all"}, checks, "vs paper", used)
            if j == 0:   # Check, on the main value: the gold is better supported by its paper than an answer by another paper.
                ok = rs[0]["answers_vs_other_paper"] == "" or rs[0]["gold_vs_paper"] > rs[0]["answers_vs_other_paper"]
                checks.append(f"(d) {col}: gold vs its paper {rs[0]['gold_vs_paper']} > answer vs another paper "
                              f"{rs[0]['answers_vs_other_paper']} -> {'OK' if ok else 'FAIL'}")

    if not args.cache_only:
        write_csv(os.path.join(out_dir, "answers.csv"), [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    if cols and not args.cache_only:
        summary, paired = summarise(rows, cols, args.n_boot, args.seed)
        write_csv(os.path.join(out_dir, "summary.csv"), summary)
        write_csv(os.path.join(out_dir, "paired_deltas.csv"), paired)
        write_csv(os.path.join(out_dir, "calibration.csv"), calib)

    json_metrics = [m for m in args.metrics if m in JSON_METRICS]
    if json_metrics:
        jsons, passages = load_jsons(args.runs_dir)
        jsons = jsons[:args.json_limit] if args.json_limit else jsons
        # Control: passages scored against another paper (own generator, same pairs on every run).
        rng_j = random.Random(args.seed + 1)
        all_ps = [(arxiv, t) for _, _, _, arxiv, parsed in jsons for _, t in passages(parsed)]
        json_floor = [("json passage", (papers[rng_j.choice([a for a in sorted(papers) if a != arxiv])], t))
                      for arxiv, t in rng_j.sample(all_ps, min(args.n_other_paper, len(all_ps)))]
        per_json = {}
        for metric in json_metrics:
            print(f"[~] {metric}: {len(jsons)} B1 JSON(s) (+ {len(ceiling)} gold answers and {len(json_floor)} "
                  "passages against another paper)")
            score, cache, names = paper_scorer(metric, args.batch_size), Cache(cache_path(out_dir, metric)), COLUMNS[metric]
            # Unsupported passage: main value below 0.5 (AlignScore P(aligned), SummaC max P(entail)).
            own = []
            for model, config, seed, arxiv, parsed in jsons:
                ps = passages(parsed)
                if not ps:
                    continue
                vals = cache.run([(papers[arxiv], t) for _, t in ps], score, chunk=64)
                own += vals
                row = per_json.setdefault((model, config, seed, arxiv), {"model": model, "config": config, "seed": seed,
                                                                          "arxiv_id": arxiv, "n_passages": len(vals)})
                for j, col in enumerate(names):
                    row[f"{col}_mean"] = round(statistics.mean(v[j] for v in vals), 4)
                row[f"{names[0]}_unsupported_share"] = round(sum(1 for v in vals if v[0] < 0.5) / len(vals), 4)
            extra = cache.run([it for _, it in ceiling + json_floor], score, chunk=32)
            _free()
            for j, col in enumerate(names):
                rs = control_rows(col, "passages", [("json passage", v[j]) for v in own],
                                  [("json passage", it) for _, it in ceiling], json_floor,
                                  [v[j] for v in extra[:len(ceiling)]], [v[j] for v in extra[len(ceiling):]])
                paper_calib += rs[1:]   # one subset only: "all" repeats it
                c_j = best(col)
                f_j = common_refs.get((col, "json passage"), (None, rs[1]["passages_vs_other_paper"] or None))[1]
                fn = None if col in RAW_ONLY else normalizer(col, c_j, f_j)
                used.append({"metric": col, "subset": "json passage", "ceiling": c_j, "floor": f_j if f_j is None else round(f_j, 4),
                             "normalized": int(bool(fn))})
                checks.append(f"(h) {col} json passages: raw P(contradiction), not normalized" if col in RAW_ONLY else
                              f"(h) {col} json passages: ceiling {c_j} vs floor {f_j} -> "
                              f"{'OK' if fn else 'WARN (ceiling not better than floor: not normalized)'}")
                for row in per_json.values():
                    if fn and f"{col}_mean" in row:
                        row[f"{col}_n_mean"] = round(fn(row[f"{col}_mean"]), 4)
                if j == 0:
                    ok = rs[0]["passages_vs_other_paper"] == "" or rs[0]["gold_vs_paper"] > rs[0]["passages_vs_other_paper"]
                    checks.append(f"(e) {col}: gold vs its paper {rs[0]['gold_vs_paper']} > passage vs another paper "
                                  f"{rs[0]['passages_vs_other_paper']} -> {'OK' if ok else 'FAIL'}")
        if not args.cache_only:
            per_json = list(per_json.values())
            write_csv(os.path.join(out_dir, "json_faithfulness.csv"), per_json)
            g = defaultdict(list)
            for r in per_json:
                g[(r["model"], r["config"])].append(r)
            summary_rows = []
            for (m, c), rs in sorted(g.items(), key=lambda kv: (model_order(kv[0][0]), kv[0][1])):
                item = {"model": m, "config": c, "n_jsons": len(rs)}
                for col in [k for k in rs[0] if k.endswith(("_mean", "_unsupported_share"))]:
                    item[col] = round(statistics.mean(statistics.mean(x[col] for x in rs if x["arxiv_id"] == a)
                                                      for a in {x["arxiv_id"] for x in rs}), 4)
                summary_rows.append(item)
            write_csv(os.path.join(out_dir, "json_summary.csv"), summary_rows)

    if paper_calib and not args.cache_only:
        write_csv(os.path.join(out_dir, "calibration_paper.csv"), paper_calib)
    if used and not args.cache_only:
        write_csv(os.path.join(out_dir, "references.csv"), used)

    # Check: same answers as BERTScore's answers.csv, when it exists (text and abstention flag).
    bs = os.path.join(args.runs_dir, "bertscore", "answers.csv")
    if os.path.exists(bs) and not args.limit:
        ref = {(r["condition"], r["reader"], r["summarizer"], r["config"], r["seed"], r["question_id"]): r for r in read_csv(bs)}
        mine = {(r["condition"], r["reader"], r["summarizer"], r["config"], str(r["seed"]), r["question_id"]): r for r in rows}
        diff = [k for k in mine if k not in ref or ref[k]["answer"].strip() != mine[k]["answer"] or int(ref[k]["abstained"]) != mine[k]["abstained"]]
        checks.append(f"(c) answers vs bertscore/answers.csv: {len(mine)} here, {len(ref)} there, {len(diff)} differing -> "
                      f"{'OK' if not diff and len(mine) == len(ref) else 'FAIL'}")
    if not args.cache_only:
        with open(os.path.join(out_dir, "verification.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(checks) + "\n")
    print("\n".join(checks))
    if any(c.endswith("FAIL") for c in checks):
        raise SystemExit("[!] Verification failed: see verification.txt")


if __name__ == "__main__":
    main()
