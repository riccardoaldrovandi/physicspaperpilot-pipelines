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
Against the paper (faithfulness: is the answer, or the JSON, supported by the paper's text?):
  align_paper  AlignScore-large, context = full PDF text, claim = the answer
  summac_paper SummaC-ZS, document = full PDF text (every sentence), summary = the answer
  align_json   AlignScore-large of every passage of each B1 JSON (json_semantic.passages) against the
               paper: mean over passages, and share of passages below 0.5 (unsupported)
  summac_json  SummaC-ZS of the same passages against the paper: mean, and share below 0 (more
               contradicted than entailed)
Abstentions are flagged as in bertscore_analysis.py and kept apart in the summary.
Naming: *_gold compares the answer with the gold answer (R = the gold is contained in the answer, P =
the answer is contained in the gold); *_paper and *_json compare the answer or the JSON with the paper
(faithfulness: is it supported by the paper?).

Models load only when something is not cached yet, so a run with every metric is fast once the caches
exist. --cache-only fills the caches and writes no table: on a cluster, one job per heavy metric
(summac_paper, align_json, summac_json), then one run with every metric where the caches are.

Outputs in <runs-dir>/semantic/: answers.csv (one row per answer), summary.csv, paired_deltas.csv
(B/C - A, same reader and config, 95% bootstrap CI over papers), calibration.csv (per metric: gold
against itself, answers, answers against the gold of another paper), json_faithfulness.csv and
json_summary.csv, verification.txt; cache_<metric>.jsonl makes reruns fast.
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
from bertscore_analysis import QTYPES, bootstrap, comparisons, groups, is_abstention, label, paper_macro, per_question  # noqa: E402
from common import describe, model_order, read_csv, write_csv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD_METRICS = ["bleurt", "sbert", "simcse", "scibert", "bartscore", "align_gold", "summac_gold"]
PAPER_METRICS = ["align_paper", "summac_paper"]
JSON_METRICS = ["align_json", "summac_json"]
ALL_METRICS = GOLD_METRICS + PAPER_METRICS + JSON_METRICS
COLUMNS = {"bleurt": ["bleurt"], "sbert": ["sbert"], "simcse": ["simcse"],
           "scibert": ["scibert_P", "scibert_R", "scibert_F"], "bartscore": ["bart_P", "bart_R", "bart_F"],
           "align_gold": ["align_gold_P", "align_gold_R"], "summac_gold": ["summac_gold_P", "summac_gold_R"],
           "align_paper": ["align_paper"], "summac_paper": ["summac_paper"]}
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
def score_gold(metric, rows, gold, cache, batch_size, extra_pairs=()):
    """Values of metric for each row (answer vs gold) and for extra (candidate, reference) pairs."""
    pairs = [(r["answer"] or ".", gold[r["question_id"]]) for r in rows] + list(extra_pairs)
    if metric in ("align_gold", "summac_gold"):
        base = Lazy(lambda: align_scorer(batch_size) if metric == "align_gold" else summac_scorer())
        # P: claim = answer, context = gold; R: claim = gold, context = answer.
        fn = lambda items: [tuple(x) for x in zip(base([r for _, r in items], [c for c, _ in items]),
                                                    base([c for c, _ in items], [r for _, r in items]))]
    else:
        fn = Lazy({"bleurt": lambda: bleurt_scorer(batch_size), "sbert": lambda: embedding_scorer("sbert", batch_size),
                   "simcse": lambda: embedding_scorer("simcse", batch_size), "scibert": lambda: scibert_scorer(batch_size),
                   "bartscore": lambda: bart_scorer(batch_size)}[metric])
    vals = cache.run(pairs, fn)
    _free()
    return vals[:len(rows)], vals[len(rows):], fn


def score_paper(metric, rows, papers, cache, batch_size):
    fn0 = Lazy(lambda: align_scorer(batch_size) if metric == "align_paper" else summac_scorer())
    items = [(papers[r["arxiv_id"]], r["answer"] or ".") for r in rows]
    vals = cache.run(items, lambda its: [(v,) for v in fn0([d for d, _ in its], [s for _, s in its])], chunk=32)
    _free()
    return vals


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
    ap.add_argument("--limit", type=int, default=None, help="Only the first N answers (tests)")
    ap.add_argument("--json-limit", type=int, default=None, help="Only the first N B1 JSONs (tests)")
    ap.add_argument("--cache-only", action="store_true", help="Fill the caches of --metrics, write no table")
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(args.runs_dir, "semantic")
    os.makedirs(out_dir, exist_ok=True)

    rows, gold, questions = load_answers(args.runs_dir, args.benchmark_dir)
    if args.limit:
        rows = rows[:args.limit]
    print(f"[~] {len(rows)} short/open answers from {args.runs_dir}")
    rng = random.Random(args.seed)
    answered = [r for r in rows if not r["abstained"]]
    mism = []
    for r in rng.sample(answered, min(args.n_mismatched, len(answered))):
        other = [q for q in gold if questions[q]["arxiv_id"] != r["arxiv_id"] and questions[q]["question_type"] == r["question_type"]]
        mism.append((r["answer"], gold[rng.choice(other)]))
    golds = sorted({r["question_id"] for r in rows})
    identity = [(gold[q], gold[q]) for q in golds]

    calib, checks, cols = [], [], []
    for metric in [m for m in args.metrics if m in GOLD_METRICS]:
        print(f"[~] {metric}")
        cache = Cache(os.path.join(out_dir, f"cache_{metric}.jsonl"))
        vals, extra, fn = score_gold(metric, rows, gold, cache, args.batch_size, mism + identity)
        names = COLUMNS[metric]
        for r, v in zip(rows, vals):
            r.update(dict(zip(names, v)))
        cols += names
        ev_mism, ev_id = extra[:len(mism)], extra[len(mism):]
        for j, c in enumerate(names):
            ans = [r[c] for r in answered]
            calib.append({"metric": c, "gold_vs_itself": round(statistics.mean(v[j] for v in ev_id), 4),
                          "answers_answered": round(statistics.mean(ans), 4),
                          "answers_vs_other_paper_gold": round(statistics.mean(v[j] for v in ev_mism), 4),
                          "n_answers": len(ans), "n_mismatched": len(mism)})
        # Check: the gold scores at least as high against itself as a mismatched pair, for every metric.
        ok = all(c["gold_vs_itself"] > c["answers_vs_other_paper_gold"] for c in calib if c["metric"] in names)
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
    for metric in [m for m in args.metrics if m in PAPER_METRICS]:
        print(f"[~] {metric}")
        vals = score_paper(metric, rows, papers, Cache(os.path.join(out_dir, f"cache_{metric}.jsonl")), args.batch_size)
        for r, v in zip(rows, vals):
            r[metric] = v[0]
        cols.append(metric)
        ans = [r[metric] for r in answered]
        calib.append({"metric": metric, "answers_answered": round(statistics.mean(ans), 4), "n_answers": len(ans)})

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
        per_json = {}
        for metric in json_metrics:
            print(f"[~] {metric}: {len(jsons)} B1 JSON(s)")
            scorer = Lazy(lambda: align_scorer(args.batch_size) if metric == "align_json" else summac_scorer())
            cache = Cache(os.path.join(out_dir, f"cache_{metric}.jsonl"))
            low = 0.5 if metric == "align_json" else 0.0   # AlignScore 0..1; SummaC-ZS -1..1 (below 0: contradicted)
            for model, config, seed, arxiv, parsed in jsons:
                ps = passages(parsed)
                if not ps:
                    continue
                vals = cache.run([(papers[arxiv], t) for _, t in ps],
                                 lambda its: [(v,) for v in scorer([d for d, _ in its], [s for _, s in its])], chunk=64)
                v = [x[0] for x in vals]
                row = per_json.setdefault((model, config, seed, arxiv), {"model": model, "config": config, "seed": seed,
                                                                          "arxiv_id": arxiv, "n_passages": len(v)})
                row[f"{metric}_mean"] = round(statistics.mean(v), 4)
                row[f"{metric}_unsupported_share"] = round(sum(1 for x in v if x < low) / len(v), 4)
            _free()
        if not args.cache_only:
            per_json = list(per_json.values())
            write_csv(os.path.join(out_dir, "json_faithfulness.csv"), per_json)
            g = defaultdict(list)
            for r in per_json:
                g[(r["model"], r["config"])].append(r)
            summary_rows = []
            for (m, c), rs in sorted(g.items(), key=lambda kv: (model_order(kv[0][0]), kv[0][1])):
                item = {"model": m, "config": c, "n_jsons": len(rs)}
                for metric in json_metrics:
                    for k in ("mean", "unsupported_share"):
                        col = f"{metric}_{k}"
                        item[col] = round(statistics.mean(statistics.mean(x[col] for x in rs if x["arxiv_id"] == a)
                                                          for a in {x["arxiv_id"] for x in rs}), 4)
                summary_rows.append(item)
            write_csv(os.path.join(out_dir, "json_summary.csv"), summary_rows)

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
