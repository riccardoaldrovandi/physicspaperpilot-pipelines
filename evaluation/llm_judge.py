"""LLM-as-judge of the short and open answers, with Claude through Claude Code in non-interactive mode.

For every answer the judge sees what the human reviewer saw (review_sheet.py): the question, the gold
answer, its numbered key points, the expected numeric values and the answer; not the model nor the
pipeline. It returns, as JSON validated against a schema:
  judgement           correct | partial | wrong | abstention (same definitions as the human review)
  keypoints_covered   numbers of the gold key points present in the answer
  reason              one or two sentences
Each call: `claude -p` with its own system prompt (Claude Code's is replaced), no tools, no MCP, no
session saved, run from an empty folder (no CLAUDE.md, no memory). Usage counts against the Claude
subscription, not an API key.

Pacing (Claude Pro): --max-calls per run (default 300) and --sleep between calls; if Claude Code
reports a usage limit the run stops cleanly. judgements.jsonl is the cache: a rerun only judges
what is missing, so the work can be spread over several days.

  python evaluation/llm_judge.py --runs-dir runs/pdf --validate evaluation/human_review/revisione_qwen38_nothink_s0.xlsx \
      --bertscore-answers runs/pdf/bertscore/answers.csv          # the 60 reviewed answers, agreement with the human
  python evaluation/llm_judge.py --runs-dir runs/pdf              # every A and B answer, up to --max-calls
Outputs in <runs-dir>/llm_judge/: judgements.jsonl (cache, one line per judged answer), answers.csv,
summary.csv (share correct / correct+partial / key-point coverage per model, config, pipeline,
question type, macro over papers), validation.csv and validation.txt with --validate.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bertscore_analysis import QTYPES, is_abstention, label, groups, paper_macro, per_question  # noqa: E402
from common import CONDITION, describe, model_order, read_csv, write_csv  # noqa: E402

PROMPT_VERSION = "judge-v1"
SYSTEM_PROMPT = """You are an expert grader for a physics question-answering benchmark. You compare a model's answer with a gold answer written by the benchmark authors from the paper. You do not have the paper: judge only against the gold answer and its key points.

Give one judgement:
- correct: contains the essential key points of the gold answer, without factual errors. Paraphrases count; extra correct detail is fine; different notation for the same quantity (1,478 vs 1478, gamma vs γ) is fine.
- partial: contains some of the key points, or has a minor inaccuracy.
- wrong: a factual error, an answer to a different question, or none of the key points.
- abstention: the answer says the information cannot be recovered (for example "NOT RECOVERABLE FROM STRUCTURED SUMMARY" or "Not specified in the paper") without giving an answer.

Also list the numbers of the gold key points that the answer contains (a key point counts if its meaning is present, in any wording). If expected numeric values are given, a key point that depends on a number counts only if the answer's number is the same (up to rounding or notation).

Reply only with the JSON object required by the schema."""
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["judgement", "keypoints_covered", "reason"],
          "properties": {"judgement": {"type": "string", "enum": ["correct", "partial", "wrong", "abstention"]},
                         "keypoints_covered": {"type": "array", "items": {"type": "integer"}},
                         "reason": {"type": "string"}}}
HUMAN = {"corretta": "correct", "parziale": "partial", "sbagliata": "wrong", "astensione": "abstention"}
ORD = {"correct": 2, "partial": 1, "wrong": 0, "abstention": 0}
CWD = os.path.expanduser("~/.cache/ppp_judge_cwd")
LIMIT_WORDS = ("usage limit", "rate limit", "limit reached", "credit balance", "quota")


class LimitReached(Exception):
    pass


def user_prompt(q, k):
    try:
        kps = json.loads(k.get("key_points") or "[]")
    except json.JSONDecodeError:
        kps = [k.get("key_points", "")]
    try:
        nums = json.loads(k.get("numeric_targets_json") or "[]")
    except json.JSONDecodeError:
        nums = []
    lines = [f"Question type: {q['question_type']}", f"Question: {q['question']}", "", f"Gold answer: {k['gold_answer']}", "",
             "Gold key points:"] + [f"{i}. {kp}" for i, kp in enumerate(kps, 1)]
    if nums:
        lines += ["", "Expected numeric values: " + json.dumps(nums, ensure_ascii=False)]
    return "\n".join(lines), len(kps)


def judge(question_prompt, answer, model, timeout):
    prompt = question_prompt + "\n\nAnswer to grade:\n" + (answer.strip() or "(empty answer)")
    cmd = ["claude", "-p", prompt, "--system-prompt", SYSTEM_PROMPT, "--tools", "", "--strict-mcp-config",
           "--no-session-persistence", "--output-format", "json", "--model", model, "--json-schema", json.dumps(SCHEMA)]
    proc = subprocess.run(cmd, cwd=CWD, capture_output=True, text=True, timeout=timeout)
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        text = (proc.stdout + proc.stderr).lower()
        if any(w in text for w in LIMIT_WORDS):
            raise LimitReached((proc.stdout + proc.stderr)[:300])
        raise RuntimeError(f"claude -p failed (exit {proc.returncode}): {(proc.stdout + proc.stderr)[:300]}")
    if out.get("is_error") or not out.get("structured_output"):
        text = str(out.get("result", "")).lower()
        if any(w in text for w in LIMIT_WORDS):
            raise LimitReached(str(out.get("result"))[:300])
        raise RuntimeError(f"claude -p error: {str(out.get('result'))[:300]}")
    u = out.get("usage", {})
    return out["structured_output"], {"model_used": next(iter(out.get("modelUsage", {})), model),
                                      "input_tokens": u.get("input_tokens", 0), "cache_creation": u.get("cache_creation_input_tokens", 0),
                                      "cache_read": u.get("cache_read_input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
                                      "list_cost_usd": out.get("total_cost_usd", 0)}


def load_answers(runs_dir, benchmark_dir, conditions):
    questions = {r["question_id"]: r for r in read_csv(os.path.join(benchmark_dir, "01_questions_for_models", "questions_public.csv"))}
    rows = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*.csv"))):
        meta = None if path.endswith(".evidence_fields.csv") else describe(path)
        if not meta or meta["condition"] not in conditions:
            continue
        for r in read_csv(path):
            q = questions.get(r["question_id"])
            if q and q["question_type"] in QTYPES:
                rows.append({**meta, "question_id": r["question_id"], "arxiv_id": q["arxiv_id"], "question_type": q["question_type"],
                             "abstained": int(is_abstention(r["model_answer"])), "answer": r["model_answer"].strip()})
    return rows, questions


def cache_key(model, qid, answer):
    return hashlib.sha1("\x1f".join([PROMPT_VERSION, model, qid, answer]).encode("utf-8")).hexdigest()


def run(items, questions, key, model, cache_path, max_calls, sleep, timeout):
    """items: rows with question_id and answer. Judges the missing ones (at most max_calls); returns key -> record."""
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                cache[rec["key"]] = rec
    todo = list(dict.fromkeys(cache_key(model, r["question_id"], r["answer"]) for r in items))
    todo = [k for k in todo if k not in cache]
    by_key = {cache_key(model, r["question_id"], r["answer"]): r for r in items}
    print(f"[~] {len(items)} answers, {len(items) - sum(1 for r in items if cache_key(model, r['question_id'], r['answer']) in todo)} already judged, "
          f"{len(todo)} to judge; this run: at most {max_calls}")
    done, cost, t0 = 0, 0.0, time.time()
    with open(cache_path, "a", encoding="utf-8") as f:
        for k in todo[:max_calls]:
            r = by_key[k]
            qp, n_kp = user_prompt(questions[r["question_id"]], key[r["question_id"]])
            for attempt in range(3):
                try:
                    verdict, usage = judge(qp, r["answer"], model, timeout)
                    break
                except LimitReached as e:
                    print(f"\n[!] Usage limit reached after {done} judgement(s): {e}\n    Rerun later: it resumes from here.")
                    return cache, True
                except (RuntimeError, subprocess.TimeoutExpired) as e:
                    print(f"\n[!] {r['question_id']}: {e} (attempt {attempt + 1}/3)")
                    time.sleep(10 * (attempt + 1))
            else:
                continue
            kps = sorted({i for i in verdict["keypoints_covered"] if 1 <= i <= n_kp})
            rec = {"key": k, "prompt_version": PROMPT_VERSION, "judge_model": model, "question_id": r["question_id"], "answer": r["answer"],
                   "judgement": verdict["judgement"], "keypoints_covered": kps, "n_keypoints": n_kp, "reason": verdict["reason"],
                   **usage, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            cache[k] = rec
            done += 1
            cost += usage["list_cost_usd"]
            print(f"  {done}/{min(max_calls, len(todo))} {r['question_id']} {verdict['judgement']:10} "
                  f"({time.time() - t0:.0f}s, list-price equivalent so far ${cost:.3f})", end="\r", flush=True)
            time.sleep(sleep)
    print(f"\n[+] {done} new judgement(s), list-price equivalent ${cost:.3f} (not billed on a subscription)")
    return cache, False


def kappa(a, b, weights=None):
    """Cohen's kappa; weights='linear' on the ordinal scale correct 2 / partial 1 / wrong+abstention 0."""
    cats = sorted(set(a) | set(b))
    n = len(a)
    if weights:
        w = lambda x, y: abs(ORD[x] - ORD[y]) / 2
    else:
        w = lambda x, y: float(x != y)
    obs = sum(w(x, y) for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    exp = sum(pa[x] * pb[y] * w(x, y) for x in cats for y in cats) / n / n
    return 1 - obs / exp if exp else None


def validate(xlsx, bertscore_answers, questions, key, model, cache_path, out_dir, args):
    from review_correlation import load
    from scipy.stats import spearmanr
    rows, (reader, config, seed) = load(xlsx, bertscore_answers)
    items = [{"question_id": r["question_id"], "answer": r["answer"]} for r in rows]
    cache, stopped = run(items, questions, key, model, cache_path, args.max_calls, args.sleep, args.timeout)
    if stopped:
        return
    out = []
    for r in rows:
        j = cache.get(cache_key(model, r["question_id"], r["answer"]))
        if not j:
            continue
        out.append({"riga": r["riga"], "question_id": r["question_id"], "question_type": r["question_type"], "condition": r["condition"],
                    "human": HUMAN[r["judgement"]], "judge": j["judgement"], "human_kp": round(r["human_kp"], 4),
                    "judge_kp": round(len(j["keypoints_covered"]) / j["n_keypoints"], 4) if j["n_keypoints"] else "",
                    "judge_reason": j["reason"], "answer": r["answer"]})
    write_csv(os.path.join(out_dir, f"validation_{model}.csv"), out)
    h, m = [o["human"] for o in out], [o["judge"] for o in out]
    agree = sum(x == y for x, y in zip(h, m))
    lines = [f"Judge {model} ({PROMPT_VERSION}) vs human review {os.path.basename(xlsx)} ({reader} {config} s{seed}): {len(out)} answers",
             f"exact agreement: {agree}/{len(out)} = {100 * agree / len(out):.1f}%",
             f"Cohen kappa (4 classes): {kappa(h, m):.3f}; linearly weighted on correct 2 / partial 1 / wrong+abstention 0: {kappa(h, m, 'linear'):.3f}",
             f"Spearman key-point coverage human vs judge: {spearmanr([o['human_kp'] for o in out], [o['judge_kp'] for o in out]).statistic:.3f}",
             "confusion (rows human, columns judge):"]
    cats = ["correct", "partial", "wrong", "abstention"]
    lines.append("            " + " ".join(f"{c:>10}" for c in cats))
    for c in cats:
        lines.append(f"{c:>11} " + " ".join(f"{sum(1 for x, y in zip(h, m) if x == c and y == d):>10}" for d in cats))
    # Paired A - B, as the metrics are used: does the judge move with the human on the same question?
    by_q = defaultdict(dict)
    for o in out:
        by_q[o["question_id"]][o["condition"]] = o
    pairs = [(ORD[d["A"]["human"]] - ORD[d["B2"]["human"]], ORD[d["A"]["judge"]] - ORD[d["B2"]["judge"]]) for d in by_q.values() if "A" in d and "B2" in d]
    seen = [(x, y) for x, y in pairs if x != 0]
    lines.append(f"paired A-B: human sees a difference on {len(seen)} question(s), judge same direction on "
                 f"{sum(1 for x, y in seen if y != 0 and (x > 0) == (y > 0))}; Spearman of the differences {spearmanr(*zip(*pairs)).statistic:.3f} (n={len(pairs)})")
    with open(os.path.join(out_dir, f"validation_{model}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def summarise(rows, cache, model, out_dir):
    q_paper = {r["question_id"]: r["arxiv_id"] for r in rows}
    judged = []
    for r in rows:
        j = cache.get(cache_key(model, r["question_id"], r["answer"]))
        if j:
            judged.append({**r, "judgement": j["judgement"], "correct": int(j["judgement"] == "correct"),
                           "score": ORD[j["judgement"]] / 2, "kp_coverage": len(j["keypoints_covered"]) / j["n_keypoints"] if j["n_keypoints"] else 0.0,
                           "reason": j["reason"]})
    write_csv(os.path.join(out_dir, f"answers_{model}.csv"), judged)
    summary = []
    for k, rs in sorted(groups(judged).items(), key=lambda kv: (model_order(kv[0][1]), kv[0][3], kv[0][0], kv[0][4] != "short_answer")):
        name, config, cond, qt = label(k)
        item = {"reader": name, "config": config, "condition": cond, "question_type": qt, "n_answers": len(rs),
                "n_expected": sum(1 for r in rows if (r["condition"], r["reader"], r["summarizer"], r["config"], r["question_type"]) == k)}
        for c in ("correct", "score", "kp_coverage"):
            item[c + "_percent"] = round(100 * paper_macro(per_question(rs, c, False), q_paper)[0], 1)
        cnt = Counter(r["judgement"] for r in rs)
        item.update({f"n_{c}": cnt.get(c, 0) for c in ("correct", "partial", "wrong", "abstention")})
        summary.append(item)
    write_csv(os.path.join(out_dir, f"summary_{model}.csv"), summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-dir", default="runs/pdf")
    ap.add_argument("--benchmark-dir", default="benchmark/PhysicsPaperPilotEval_v0.3.2")
    ap.add_argument("--out-dir", default=None, help="Default: <runs-dir>/llm_judge")
    ap.add_argument("--model", default="sonnet", help="Claude Code model alias or id")
    ap.add_argument("--conditions", nargs="+", default=["A", "B2"], choices=["A", "B2", "C"])
    ap.add_argument("--max-calls", type=int, default=300, help="New judgements per run (Claude Pro: about 300 a day)")
    ap.add_argument("--sleep", type=float, default=2.0, help="Seconds between calls")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--shuffle", action="store_true", help="Judge in random order (spreads partial runs over models)")
    ap.add_argument("--validate", default=None, help="Review sheet (xlsx): judge only its answers and compare with the human")
    ap.add_argument("--bertscore-answers", default=None, help="With --validate: bertscore_analysis.py answers.csv of the same runs")
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(args.runs_dir, "llm_judge")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(CWD, exist_ok=True)
    key = {r["question_id"]: r for r in read_csv(os.path.join(args.benchmark_dir, "02_private_answer_key", "answer_key_private.csv"))}
    cache_path = os.path.join(out_dir, "judgements.jsonl")
    questions = {r["question_id"]: r for r in read_csv(os.path.join(args.benchmark_dir, "01_questions_for_models", "questions_public.csv"))}
    if args.validate:
        validate(args.validate, args.bertscore_answers or os.path.join(args.runs_dir, "bertscore", "answers.csv"),
                 questions, key, args.model, cache_path, out_dir, args)
        return
    rows, _ = load_answers(args.runs_dir, args.benchmark_dir, [CONDITION[c] for c in args.conditions])
    items = rows[:]
    if args.shuffle:
        random.Random(0).shuffle(items)
    cache, _ = run(items, questions, key, args.model, cache_path, args.max_calls, args.sleep, args.timeout)
    for s in summarise(rows, cache, args.model, out_dir):
        print(f"  {s['reader']:<20} {s['config']:<7} {s['condition']} {s['question_type']:<5} judged {s['n_answers']}/{s['n_expected']}: "
              f"correct {s['correct_percent']}%, score {s['score_percent']}%, key points {s['kp_coverage_percent']}%")


if __name__ == "__main__":
    main()
