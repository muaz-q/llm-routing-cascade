"""Load RouterBench and turn it into one row per query for a 3-model cascade.

The cascade is fixed:
  cheap  = Mixtral-8x7B   (answers every query)
  helper = Mistral-7B     (also answers every query; only used to check agreement)
  strong = GPT-4          (called only when we escalate)

Everything the cascade may look at before deciding to escalate is label-free:
the prompt, the cheap answer, and whether the helper agrees with it.
"""
import pickle
import re

import numpy as np
import pandas as pd

CHEAP = "mistralai/mixtral-8x7b-chat"
HELPER = "mistralai/mistral-7b-chat"
STRONG = "gpt-4-1106-preview"

DOMAINS = ["mmlu", "hellaswag", "grade-school-math", "arc-challenge", "winogrande", "mbpp"]
MC_DOMAINS = {"mmlu", "hellaswag", "arc-challenge", "winogrande"}

# GSM8K in RouterBench is graded by an LLM judge on a 0/0.25/0.5/0.75/1 scale.
# Correct answers mostly land on 0.75, so that is the pass mark.
PASS_MARK = 0.75


class _DataOnlyUnpickler(pickle.Unpickler):
    """Unpickler that can build pandas/numpy objects and nothing else."""

    def find_class(self, module, name):
        if module.split(".")[0] in ("pandas", "numpy") or (module, name) == ("builtins", "slice"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def safe_read_pickle(path):
    with open(path, "rb") as fh:
        return _DataOnlyUnpickler(fh).load()


def _unwrap(resp):
    s = str(resp)
    if s.startswith("['") or s.startswith('["'):
        s = s[2:-2]
    return s.replace("\\n", "\n").strip()


_MC_START = re.compile(r"^\(?([A-E])(?:\)|\.|:|\s|$)")
_MC_PHRASE = re.compile(r"(?:answer|choice|option)\s*(?:is|:)?\s*\(?([A-E])\b", re.IGNORECASE)
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_answer(resp, domain):
    """Pull the final answer out of a free-text response, or None if we cannot."""
    s = _unwrap(resp)
    if domain in MC_DOMAINS:
        m = _MC_START.match(s)
        if m:
            return m.group(1)
        m = _MC_PHRASE.search(s)
        return m.group(1).upper() if m else None
    if domain == "grade-school-math":
        nums = _NUM.findall(s)
        if not nums:
            return None
        try:
            v = float(nums[-1].replace(",", "").rstrip("."))
        except ValueError:
            return None
        return f"{v:g}"
    return None  # code: no cheap way to compare two programs


def load(path):
    raw = safe_read_pickle(path)
    raw["domain"] = raw["eval_name"].where(~raw["eval_name"].str.startswith("mmlu"), "mmlu")
    raw = raw[raw["domain"].isin(DOMAINS)].reset_index(drop=True)

    out = pd.DataFrame({
        "sample_id": raw["sample_id"],
        "domain": raw["domain"],
        "prompt": raw["prompt"].map(_unwrap),
        "cheap_resp": raw[CHEAP + "|model_response"].map(_unwrap),
    })
    for tag, model in [("cheap", CHEAP), ("helper", HELPER), ("strong", STRONG)]:
        out[f"{tag}_ok"] = (raw[model].astype(float) >= PASS_MARK).astype(int)
        out[f"{tag}_cost"] = raw[model + "|total_cost"].astype(float)

    ans = {}
    for tag, model in [("cheap", CHEAP), ("helper", HELPER), ("strong", STRONG)]:
        ans[tag] = [extract_answer(r, d) for r, d in zip(raw[model + "|model_response"], raw["domain"])]
    out["cheap_ans"], out["helper_ans"], out["strong_ans"] = ans["cheap"], ans["helper"], ans["strong"]

    def agree(a, b):
        if pd.isna(a) or pd.isna(b):
            return np.nan
        return float(a == b)

    # Label-free signal available before escalation: do the two cheap models agree?
    out["agree_helper"] = [agree(a, b) for a, b in zip(out["cheap_ans"], out["helper_ans"])]
    # Pseudo-label available only AFTER escalation: does the strong model agree with the cheap one?
    # This is what a deployed system can learn from without any human labels.
    out["pseudo_ok"] = [agree(a, b) for a, b in zip(out["cheap_ans"], out["strong_ans"])]
    return out
