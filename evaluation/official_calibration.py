"""Ceiling and floor of the package's answer metrics (evaluate_v3.py), as a check of their scale.

The official metrics are shares (key points matched, tokens in common): 0 and 1 already mean
something, so they are not rescaled. This checks that they behave as such, by question type:
  ceiling  the gold answer scored as an answer to its own question (a correct answer in the gold's
           words: the key-point rule should match every key point)
  floor    --n-mismatched answered answers scored against the gold and key points of a question of
           another paper, same type (an unrelated answer: should be near 0)
Columns: keypoint_coverage, token_f1, token_recall, rougeL_f1. Same functions as evaluate_v3.py (best
over reference answers, key-point aliases and anchor-token rule). Output: <out> CSV and a printout.
Usage, from the repository root:
  python evaluation/official_calibration.py --runs-dir runs/pdf --out runs/pdf/scores/calibration_official.csv
"""
import argparse
import os
import random
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_evaluator, read_csv, write_csv  # noqa: E402
from semantic_metrics import load_answers  # noqa: E402

COLUMNS = ["keypoint_coverage", "token_f1", "token_recall", "rougeL_f1"]


def scores(ev, answer, qid, refs, lexicon):
    best = [max(v) for v in zip(*[(ev.token_prf(answer, r)[2], ev.token_prf(answer, r)[1], ev.rouge_l_prf(answer, r)[2]) for r in refs[qid]])]
    _, _, kc, _, _ = ev.keypoint_scores(answer, qid, lexicon)
    return {"keypoint_coverage": kc if kc != "" else None, "token_f1": best[0], "token_recall": best[1], "rougeL_f1": best[2]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-dir", default="runs/pdf")
    ap.add_argument("--benchmark-dir", default="benchmark/PhysicsPaperPilotEval_v0.3.2")
    ap.add_argument("--n-mismatched", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ev = load_evaluator(args.benchmark_dir)
    key = {r["question_id"]: r for r in read_csv(os.path.join(args.benchmark_dir, "02_private_answer_key", "answer_key_private.csv"))}
    refs = {q: (ev.safe_json(k.get("reference_answers_json", ""), [k["gold_answer"]]) or [k["gold_answer"]]) for q, k in key.items()}
    lexicon = defaultdict(list)
    for row in read_csv(os.path.join(args.benchmark_dir, "02_private_answer_key", "keypoints_lexicon.csv")):
        lexicon[row["question_id"]].append({"keypoint_id": row["keypoint_id"], "key_point": row["key_point"],
                                            "accepted_phrases": ev.safe_json(row.get("accepted_phrases_json", ""), [])})
    rows, gold, questions = load_answers(args.runs_dir, args.benchmark_dir)
    answered = [r for r in rows if not r["abstained"]]
    rng = random.Random(args.seed)
    ceiling = defaultdict(list)
    for q in sorted({r["question_id"] for r in rows}):
        ceiling[questions[q]["question_type"]].append(scores(ev, gold[q], q, refs, lexicon))
    floor, own = defaultdict(list), defaultdict(list)
    for r in rng.sample(answered, min(args.n_mismatched, len(answered))):
        other = sorted(q for q in gold if questions[q]["arxiv_id"] != r["arxiv_id"] and questions[q]["question_type"] == r["question_type"])
        floor[r["question_type"]].append(scores(ev, r["answer"], rng.choice(other), refs, lexicon))
    for r in answered:
        own[r["question_type"]].append(scores(ev, r["answer"], r["question_id"], refs, lexicon))
    mean = lambda xs, c: round(statistics.mean(x[c] for x in xs if x[c] is not None), 4)
    out = []
    for t in sorted(ceiling):
        for c in COLUMNS:
            out.append({"metric": c, "subset": t, "gold_vs_itself": mean(ceiling[t], c), "answers_answered": mean(own[t], c),
                        "answers_vs_other_paper_gold": mean(floor[t], c), "n_gold": len(ceiling[t]),
                        "n_answers": len(own[t]), "n_mismatched": len(floor[t])})
    write_csv(args.out, out)
    print(f"{'metric':18} {'type':13} {'ceiling':>8} {'answers':>8} {'floor':>8}")
    for o in out:
        print(f"{o['metric']:18} {o['subset']:13} {o['gold_vs_itself']:8.4f} {o['answers_answered']:8.4f} {o['answers_vs_other_paper_gold']:8.4f}")
    print(f"[+] {args.out}")


if __name__ == "__main__":
    main()
