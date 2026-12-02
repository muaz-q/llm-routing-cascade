"""The paced cascade with real models: a small local model answers, its own token
probabilities give the confidence, and a bigger local model is called only when the
pacing rule says the money left allows it. Same rule as simulate.Paced, one question
at a time, so it can be driven interactively.
"""
import json
import math
import re
import urllib.request
from collections import deque

import numpy as np

OLLAMA = "http://localhost:11434/api/chat"


def instruction(question):
    if re.search(r"\bA\)", question):
        return "Reply with only the letter of the correct option."
    return "Work it out carefully, then reply with only the final answer: a number, a word or a short phrase."


def ask(model, question, max_tokens, logprobs=False, timeout=300):
    """One call to a local Ollama model. max_tokens caps the answer, so the price of a call is bounded."""
    body = {"model": model, "stream": False, "options": {"temperature": 0, "num_predict": max_tokens},
            "messages": [{"role": "system", "content": instruction(question)},
                         {"role": "user", "content": question}]}
    if logprobs:
        body["logprobs"] = True
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def p_wrong_from_logprobs(logprobs, max_tokens=8):
    """1 - geometric mean probability of the first answer tokens: how unsure the model
    was of the words it picked. One forward pass, no second model needed."""
    lps = [t["logprob"] for t in logprobs if t["token"].strip()][:max_tokens]
    if not lps:
        return 1.0
    return 1.0 - math.exp(sum(lps) / len(lps))


def strong_answer_cap(strong_credits, prompt_tokens, price, cap):
    """Longest strong answer (in tokens) that the money set aside for this call can pay for, at most `cap`.
    Because the model is told this max_tokens, the call can never cost more than strong_credits."""
    return int(max(0, min(cap, strong_credits / price - prompt_tokens)))


def prompt_tokens_upper(question):
    """A safe over-estimate of the prompt tokens for a question (chat template + instruction + question).
    English text is about 4 characters per token; counting 2 keeps the estimate on the safe side."""
    return 45 + len(question) // 2


class LivePacer:
    """Paced escalation for a live session of roughly `planned` questions.

    budget = planned * (cheap cost + frac * strong cost), using the expected costs.
    Before each escalation: q = (money left - cheap calls still owed) / (strong price * questions left);
    escalate when this question's P(wrong) is in the top q of the recent scores.
    """

    def __init__(self, planned, frac, cheap_cost, strong_cost, seed_scores, window=50):
        self.planned = planned
        self.avg_cheap, self.avg_strong = cheap_cost, strong_cost
        self.cheap_hi = 1.5 * cheap_cost  # a pessimistic cheap price for the questions still to come
        self.budget = planned * (cheap_cost + frac * strong_cost)
        self.spent = 0.0
        self.done = 0
        self.recent = deque(seed_scores, maxlen=window)
        # What a FrugalGPT-style fixed rule would use: chosen once, before the session.
        self.fixed_thr = float(np.quantile(seed_scores, 1 - frac)) if len(seed_scores) else 0.5

    @property
    def left(self):
        return max(1, self.planned - self.done)  # past the plan, treat every question as the last

    def cheap_answer_cap(self, prompt_tokens, price, cap, floor=8):
        """Longest cheap answer this question can afford while keeping the reserve for the questions after it."""
        credits = self.budget - self.spent - (self.left - 1) * self.cheap_hi
        return int(max(floor, min(cap, credits / price - prompt_tokens)))

    def pay(self, cost, strong):
        self.spent += cost
        if strong:
            self.avg_strong = 0.7 * self.avg_strong + 0.3 * cost
        else:
            self.avg_cheap = 0.7 * self.avg_cheap + 0.3 * cost
            self.cheap_hi = max(self.cheap_hi, 1.5 * cost)

    def decide(self, p_wrong, strong_max):
        """Returns (escalate, info). Call after paying for this question's cheap answer.
        strong_max is the most the strong call can cost (prompt + max_tokens), so the guard is exact."""
        remaining = self.budget - self.spent
        owed = (self.left - 1) * self.avg_cheap  # cheap calls for the questions after this one
        q = float(np.clip((remaining - owed) / (self.left * self.avg_strong), 0, 1))
        scores = np.fromiter(self.recent, float)
        thr = np.inf if q <= 0 or not len(scores) else (-np.inf if q >= 1 else float(np.quantile(scores, 1 - q)))
        # credits this question's strong call may use and still leave the pessimistic cheap price
        # for every question after it; the strong answer length is capped to fit inside this.
        strong_credits = remaining - (self.left - 1) * self.cheap_hi
        safe = strong_credits >= strong_max
        escalate = bool(p_wrong >= thr and safe)
        self.recent.append(p_wrong)
        self.done += 1
        return escalate, {"q": q, "threshold": thr, "safe": safe, "fixed": p_wrong >= self.fixed_thr,
                          "strong_credits": strong_credits}
