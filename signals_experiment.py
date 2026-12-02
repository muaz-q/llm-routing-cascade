"""Next step: a confidence signal that survives a change of task type.

The RouterBench scorer (trained on five task types) fell to a coin flip on the sixth.
Here we test two signals that need no training at all, so there is nothing to go stale:
  token probability  - how sure the cheap model was of the answer it wrote (one call)
  self-consistency   - ask the cheap model 4 more times at temperature 0.8; how often does it repeat itself?
against a scorer trained on the other task types, exactly like before.

Models are local (Ollama): cheap = qwen2.5:0.5b, strong = llama3.2 3B. Questions are real RouterBench
questions; the right answer is GPT-4's answer on questions RouterBench marks GPT-4 correct on.

    python signals_experiment.py collect     # ~80 min, resumable (writes data/local_signals.jsonl)
    python signals_experiment.py analyze     # tables + figure in results_signals/
"""
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from rbcascade.data import extract_answer  # noqa: E402

CHEAP, STRONG = "qwen2.5:0.5b", "llama3.2"
PRICE = {CHEAP: 0.5, STRONG: 3.0}  # credits per token = model size in billions
DOMAINS = ["mmlu", "hellaswag", "arc-challenge", "winogrande", "grade-school-math"]
PER_DOMAIN = 60  # ~16 s per question on this laptop (5 cheap calls + 1 strong)
SAMPLES = 4
CACHE = ROOT / "data" / "local_signals.jsonl"
OUT = ROOT / "results_signals"


def system_for(domain):
    if domain == "grade-school-math":
        return "Work it out carefully, then reply with only the final number."
    return "Reply with only the letter of the correct option."


def chat(model, domain, prompt, max_tokens, temperature=0.0, logprobs=False, seed=0):
    body = {"model": model, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens, "seed": seed},
            "messages": [{"role": "system", "content": system_for(domain)}, {"role": "user", "content": prompt}]}
    if logprobs:
        body["logprobs"] = True
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def questions():
    from run_experiments import table
    df = table()
    rows = []
    for d in DOMAINS:
        pool = df[(df.domain == d) & (df.strong_ok == 1) & df.strong_ans.notna()]
        rows.append(pool.sample(100, random_state=7).head(PER_DOMAIN))  # a prefix, so a smaller run reuses the cache
    q = pd.concat(rows)
    return q[["sample_id", "domain", "prompt", "strong_ans"]].rename(columns={"strong_ans": "gold"})


def p_wrong_tokens(logprobs, max_tokens=8):
    lps = [t["logprob"] for t in logprobs if t["token"].strip()][:max_tokens]
    return 1.0 - float(np.exp(np.mean(lps))) if lps else 1.0


def collect():
    q = questions()
    done = set()
    if CACHE.exists():
        done = {(r["stage"], r["sample_id"]) for r in map(json.loads, CACHE.read_text().splitlines())}
    CACHE.parent.mkdir(exist_ok=True)
    t0 = time.time()
    # All cheap calls first, then all strong calls, so Ollama never swaps models mid-way.
    for stage in ("cheap", "strong"):
        todo = [r for r in q.itertuples() if (stage, r.sample_id) not in done]
        for k, r in enumerate(todo):
            n_tok = 16 if r.domain == "grade-school-math" else 4
            if stage == "cheap":
                g = chat(CHEAP, r.domain, r.prompt, n_tok, logprobs=True)
                samples = [chat(CHEAP, r.domain, r.prompt, n_tok, temperature=0.8, seed=s + 1)["message"]["content"]
                           for s in range(SAMPLES)]
                rec = {"stage": stage, "sample_id": r.sample_id, "domain": r.domain, "gold": r.gold,
                       "answer": g["message"]["content"], "p_tok": p_wrong_tokens(g.get("logprobs") or []),
                       "samples": samples, "cost": (g["prompt_eval_count"] + g["eval_count"]) * PRICE[CHEAP]}
            else:
                g = chat(STRONG, r.domain, r.prompt, n_tok)
                rec = {"stage": stage, "sample_id": r.sample_id, "answer": g["message"]["content"],
                       "cost": (g["prompt_eval_count"] + g["eval_count"]) * PRICE[STRONG]}
            with CACHE.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if k % 25 == 0:
                print(f"{stage}: {k + 1}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
    print("done")


def load_table():
    recs = [json.loads(line) for line in CACHE.read_text(encoding="utf-8").splitlines()]
    cheap = pd.DataFrame([r for r in recs if r["stage"] == "cheap"]).set_index("sample_id")
    strong = pd.DataFrame([r for r in recs if r["stage"] == "strong"]).set_index("sample_id")
    df = cheap.join(strong[["answer", "cost"]], rsuffix="_strong", how="inner")
    q = questions().set_index("sample_id")
    df["prompt"] = q.loc[df.index, "prompt"]
    ex = lambda a, d: extract_answer(a, d)  # noqa: E731
    df["cheap_ans"] = [ex(a, d) for a, d in zip(df.answer, df.domain)]
    df["strong_ans"] = [ex(a, d) for a, d in zip(df.answer_strong, df.domain)]
    df["cheap_ok"] = (df.cheap_ans == df.gold).astype(int)
    df["strong_ok"] = (df.strong_ans == df.gold).astype(int)

    def consistency(row):
        votes = [ex(s, row.domain) for s in row.samples]
        return np.mean([v == row.cheap_ans and v is not None for v in votes])

    df["p_sc"] = 1 - df.apply(consistency, axis=1)
    df["p_both"] = (df.p_tok + df.p_sc) / 2  # no fitted weights: still training-free
    return df.reset_index()


def learned_scores(df, held_out):
    """The old approach: a text classifier trained on the other task types' labels."""
    from scipy.sparse import hstack, csr_matrix
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = HashingVectorizer(n_features=2 ** 16, ngram_range=(1, 2), alternate_sign=False, norm="l2")
    x = hstack([vec.transform(df.prompt + " || " + df.answer.astype(str)),
                csr_matrix(np.log1p(df.answer.str.len().to_numpy())[:, None])]).tocsr()
    src = (df.domain != held_out).to_numpy()
    m = LogisticRegression(C=1.0, max_iter=2000).fit(x[src], 1 - df.cheap_ok[src])
    return m.predict_proba(x)[:, 1]


def auroc(score, y):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, score) if 0 < y.mean() < 1 else np.nan


def pacing_shift(df, signal_of, frac=0.3, reps=40):
    """FIXED vs PACED when the stream switches to a held-out task type, with each signal."""
    from rbcascade.simulate import FixedThreshold, Paced, Prior, Stream, run
    rows = []
    for held in DOMAINS:
        p_all = signal_of(df, held)
        src, tgt = np.flatnonzero(df.domain != held), np.flatnonzero(df.domain == held)
        for rep in range(reps):
            rng = np.random.default_rng(rep)
            src_p = rng.permutation(src)
            val, before = src_p[: len(src_p) // 3], src_p[len(src_p) // 3:]
            order = np.r_[before, rng.permutation(tgt)]
            n = len(order)
            sh = np.r_[np.zeros(len(before), bool), np.ones(len(tgt), bool)]
            p = np.clip(p_all[order], 1e-4, 1 - 1e-4)
            s = Stream(base_cost=df.cost.to_numpy()[order], strong_cost=df.cost_strong.to_numpy()[order],
                       cheap_ok=df.cheap_ok.to_numpy()[order], strong_ok=df.strong_ok.to_numpy()[order],
                       pseudo_wrong=np.full(n, np.nan), p_base=p, z=np.zeros((n, 1)), shifted=sh)
            B = s.base_cost.sum() + frac * s.strong_cost.sum()
            pv, cv = p_all[val], df.cost_strong.to_numpy()[val]
            o = np.argsort(-pv)
            thr = pv[o[min(np.searchsorted(np.cumsum(cv[o]), frac * cv.sum()), len(o) - 1)]]
            cb = df.cost.to_numpy()[val]
            prior = Prior(cb.mean(), cv.mean(), np.quantile(cv, 0.99), np.quantile(cb, 0.99), rng.permutation(pv))
            for name, pol in [("fixed", FixedThreshold(thr)), ("paced", Paced())]:
                esc = run(s, pol, B, prior, seed=rep, return_mask=True)
                ok = np.where(esc, s.strong_ok, s.cheap_ok)
                spent = (s.base_cost + esc * s.strong_cost).sum()
                rows.append({"held_out": held, "policy": name, "rep": rep, "acc_shifted": ok[sh].mean(),
                             "spend": spent / B})
    return pd.DataFrame(rows)


def analyze():
    df = load_table()
    OUT.mkdir(exist_ok=True)
    lines = [f"{len(df)} RouterBench questions answered by {CHEAP} (cheap) and {STRONG} (strong), locally.", ""]
    acc = df.groupby("domain")[["cheap_ok", "strong_ok"]].mean()
    acc["rescue rate"] = df.assign(r=(df.cheap_ok == 0) & (df.strong_ok == 1)).groupby("domain").r.mean()
    lines += ["Accuracy per task type", acc.round(3).to_string(), ""]
    acc.reset_index().to_csv(OUT / "accuracy.csv", index=False)

    signals = {
        "learned (trained on the other 4 types)": lambda d, h: learned_scores(d, h),
        "token probability (no training)": lambda d, h: d.p_tok.to_numpy(),
        "self-consistency (no training)": lambda d, h: d.p_sc.to_numpy(),
        "both, averaged (no training)": lambda d, h: d.p_both.to_numpy(),
    }
    rows = []
    for name, f in signals.items():
        for held in DOMAINS:
            m = (df.domain == held).to_numpy()
            p = f(df, held)
            rescue = ((df.cheap_ok == 0) & (df.strong_ok == 1)).astype(int).to_numpy()
            rows.append({"signal": name, "held_out": held,
                         "auroc_wrong": auroc(p[m], 1 - df.cheap_ok.to_numpy()[m]),
                         "auroc_rescue": auroc(p[m], rescue[m])})
    au = pd.DataFrame(rows)
    au.to_csv(OUT / "auroc.csv", index=False)
    t = au.pivot(index="signal", columns="held_out", values="auroc_wrong")[DOMAINS]
    t["mean"] = t.mean(axis=1)
    lines += ["AUROC for spotting a wrong cheap answer on a task type the learned scorer never trained on",
              "(0.5 = coin flip)", t.round(2).to_string(), ""]
    t2 = au.pivot(index="signal", columns="held_out", values="auroc_rescue")[DOMAINS]
    t2["mean"] = t2.mean(axis=1)
    lines += ["AUROC for spotting a RESCUE (cheap wrong AND strong right: the only escalations that pay off)",
              t2.round(2).to_string(), ""]

    sim = []
    for name, f in [("learned", signals["learned (trained on the other 4 types)"]),
                    ("token probability", signals["token probability (no training)"]),
                    ("both, averaged", signals["both, averaged (no training)"])]:
        r = pacing_shift(df, f)
        r["signal"] = name
        sim.append(r)
    sim = pd.concat(sim)
    sim.to_csv(OUT / "pacing_shift.csv", index=False)
    g = sim.groupby(["signal", "policy"])[["acc_shifted", "spend"]].mean().unstack("policy")
    lines += ["Under a shift to the held-out type, 30% budget, 40 random orders each (mean over the 5 held-out types)",
              "acc_shifted = accuracy on the new type; spend = share of the budget used",
              g.round(3).to_string(), ""]
    cheap_after = df.groupby("domain").cheap_ok.mean().mean()
    lines += [f"(cheap model alone on the new type, averaged: {cheap_after:.3f})"]
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    figure(t, OUT / "signals_auroc.png")


def figure(t, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = ["#9AA3B2", "#2F6FDE", "#E8833A", "#1F9D6B"]
    w = 0.2
    x = np.arange(len(DOMAINS))
    for i, (name, row) in enumerate(t[DOMAINS].iterrows()):
        ax.bar(x + (i - 1.5) * w, row.values, w, label=name, color=colors[i % 4])
    ax.axhline(0.5, color="#C0392B", ls="--", lw=1)
    ax.text(len(DOMAINS) - 0.5, 0.505, "coin flip", color="#C0392B", ha="right", va="bottom", fontsize=9)
    ax.set_xticks(x, ["MMLU", "HellaSwag", "ARC", "Winogrande", "GSM8K"])
    ax.set_ylim(0.3, 0.95)
    ax.set_ylabel("AUROC on the unseen task type")
    ax.set_title("Which confidence signal still works on a task type it never trained on?")
    ax.legend(fontsize=8, ncol=2, loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"collect": collect, "analyze": analyze}[sys.argv[1] if len(sys.argv) > 1 else "analyze"]()
