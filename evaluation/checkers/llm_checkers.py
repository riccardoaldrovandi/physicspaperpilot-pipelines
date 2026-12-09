"""Clients of two open checkers served by vLLM (common/cluster/models.sh): MiniCheck and Prometheus 2.

Both reproduce the authors' code, called over the OpenAI-compatible API instead of their packages
(minicheck pulls the latest vLLM, which needs CUDA 13; prometheus-eval is in beta and, by default,
leaves the reference answer out of the prompt).
  MiniCheck (Bespoke-MiniCheck-7B, Tang et al. 2024; minicheck/inference.py and utils.py): system and
    user prompt of the authors through the model's chat template, one output token; P(supported) =
    the probability of "Yes" among the top 5 tokens. A claim of several sentences is split, each
    sentence takes the max over the document's chunks, the claim the min over its sentences.
  Prometheus 2 (prometheus-7b-v2.0, Kim et al. 2024; prometheus_eval/prompts.py and parser.py): absolute
    grading (1-5, rubric and reference answer) and relative grading (A or B). prompt_format "fastchat":
    /v1/completions with FastChat's "mistral" conversation, as prometheus-eval's own vLLM path;
    "chat_user": /v1/chat/completions with the system prompt before the user's text, as the README's
    transformers example (the Mistral-v0.2 chat template has no system role).
"""
import math
import re

import requests

# ---------------------------------------------------------------- MiniCheck
MINICHECK_SYSTEM = ("Determine whether the provided claim is consistent with the corresponding document. Consistency "
                    "in this context implies that all information presented in the claim is substantiated by the "
                    "document. If not, it should be considered inconsistent. Please assess the claim's consistency "
                    "with the document by responding with either \"Yes\" or \"No\".")
MINICHECK_USER = "Document: [DOCUMENT]\nClaim: [CLAIM]"


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s] or [text]


def chunks(doc, max_words):
    """Sentences of doc packed into chunks of at most max_words words (MiniCheck packs by tokens, with
    32k - 300 tokens per chunk: max_words should stay well below that)."""
    out, cur, n = [], [], 0
    for s in sentences(doc):
        w = len(s.split())
        if cur and n + w > max_words:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    return out + ([" ".join(cur)] if cur else [])


def minicheck_prob(api_base, model, doc, claim, timeout=600):
    """P(supported) of one (document chunk, claim sentence) pair, and the top tokens seen."""
    body = {"model": model, "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 5,
            "messages": [{"role": "system", "content": MINICHECK_SYSTEM},
                         {"role": "user", "content": MINICHECK_USER.replace("[DOCUMENT]", doc).replace("[CLAIM]", claim)}]}
    r = requests.post(f"{api_base}/chat/completions", json=body, timeout=timeout)
    r.raise_for_status()
    top = r.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    return sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() == "yes"), [t["token"] for t in top]


def minicheck(api_base, model, doc, claim, max_words=18000):
    """MiniCheck score of a claim against a document: min over the claim's sentences of the max over chunks."""
    per_sentence, tokens = [], []
    for s in sentences(claim):
        probs = []
        for c in chunks(doc, max_words):
            p, top = minicheck_prob(api_base, model, c, s)
            probs.append(p)
            tokens.append(top)
        per_sentence.append(max(probs))
    return min(per_sentence), tokens


# ---------------------------------------------------------------- Prometheus 2
ABS_SYSTEM_PROMPT = ("You are a fair judge assistant tasked with providing clear, objective feedback based on specific "
                     "criteria, ensuring each assessment reflects the absolute standards set for performance.")
REL_SYSTEM_PROMPT = ("You are a fair judge assistant assigned to deliver insightful feedback that compares individual "
                     "performances, highlighting how each stands relative to others within the same cohort.")
ABSOLUTE_PROMPT = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing a evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.
3. The output format should look as follows: "(write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations.

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Reference Answer (Score 5):
{reference_answer}

###Score Rubrics:
{rubric}

###Feedback: """
RELATIVE_PROMPT = """###Task Description:
An instruction (might include an Input inside it), two responses to evaluate (denoted as Response A and Response B), a reference answer, and an evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the two responses strictly based on the given evaluation criteria, not evaluating in general.
2. Make comparisons between Response A, Response B, and the Reference Answer. Instead of examining Response A and Response B separately, go straight to the point and mention about the commonalities and differences between them.
3. After writing the feedback, indicate the better response, either "A" or "B".
4. The output format should look as follows: "Feedback: (write a feedback for criteria) [RESULT] (Either "A" or "B")"
5. Please do not generate any other opening, closing, and explanations.

###Instruction:
{instruction}

###Response A:
{response_A}

###Response B:
{response_B}

###Reference Answer:
{reference_answer}

###Score Rubric:
{rubric}

###Feedback: """
SCORE_RUBRIC_TEMPLATE = """[{criteria}]
Score 1: {score1_description}
Score 2: {score2_description}
Score 3: {score3_description}
Score 4: {score4_description}
Score 5: {score5_description}"""

# prometheus_eval/parser.py
_ABS_RE = re.compile(r"""(?:\[RESULT\]|\[SCORE\]|Score:?|score:?|Result:?|\[Result\]:?|score\s+of)\s*(?:\(|\[|\s)*(\d+)
                         (?:(?:\)|\]|\s|$)|(?:/\s*5|\s*out\s*of\s*5))?(?:\s*$)""", re.IGNORECASE | re.VERBOSE)
_REL_RE = re.compile(r"""(?:\[RESULT\]|\[RESULT:\s*|\[Response\s+|\[Result\](?:\s+Response)?|\[Result:\s*|(?:^|\n)Result:?\s*)
                         \s*(A|B)(?:\])?(?:\s*$)""", re.IGNORECASE | re.VERBOSE | re.MULTILINE)


def parse_absolute(text):
    m = _ABS_RE.search(text or "")
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= 5 else None


def parse_relative(text):
    m = _REL_RE.search(text or "")
    return m.group(1).upper() if m else None


def prometheus_generate(api_base, model, system, user, prompt_format="fastchat", temperature=0.0, max_tokens=1024,
                        timeout=600):
    params = {"model": model, "temperature": temperature, "max_tokens": max_tokens, "repetition_penalty": 1.03}
    if prompt_format == "fastchat":   # FastChat "mistral": "[INST] {system}\n{user} [/INST]", BOS added by the tokenizer
        r = requests.post(f"{api_base}/completions", json={**params, "prompt": f"[INST] {system}\n{user} [/INST]"}, timeout=timeout)
        r.raise_for_status()
        return r.json()["choices"][0]["text"].strip()
    r = requests.post(f"{api_base}/chat/completions", timeout=timeout,
                      json={**params, "messages": [{"role": "user", "content": f"{system}\n\n{user}"}]})
    r.raise_for_status()
    return (r.json()["choices"][0]["message"]["content"] or "").strip()


def prometheus_absolute(api_base, model, instruction, response, reference, rubric, **kw):
    text = prometheus_generate(api_base, model, ABS_SYSTEM_PROMPT, ABSOLUTE_PROMPT.format(
        instruction=instruction, response=response, reference_answer=reference, rubric=rubric), **kw)
    return parse_absolute(text), text


def prometheus_relative(api_base, model, instruction, response_a, response_b, reference, rubric, **kw):
    text = prometheus_generate(api_base, model, REL_SYSTEM_PROMPT, RELATIVE_PROMPT.format(
        instruction=instruction, response_A=response_a, response_B=response_b, reference_answer=reference, rubric=rubric), **kw)
    return parse_relative(text), text
