"""Run every experiment and write CSVs + figures to results/.

  python run_experiments.py                 # all experiments
  python run_experiments.py --quick         # 1 seed, for a fast check
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONPATH"] = str(ROOT / "src")  # so parallel worker processes can import rbcascade

from rbcascade.data import load  # noqa: E402
from rbcascade.scorer import Scorer, auroc, ece  # noqa: E402
from rbcascade.simulate import (CheapOnly, FixedThreshold, Paced, Prior, RandomPaced,  # noqa: E402
                                Stream, budget_for, oracle, run)

RAW = ROOT / "data_raw" / "routerbench_0shot.pkl"
TABLE = ROOT / "data" / "cascade_table.pkl"
OUT = ROOT / "results"
FRACS = [0.1, 0.2, 0.3]
SHIFT_DOMAINS = ["mmlu", "hellaswag", "grade-school-math", "arc-challenge", "winogrande"]


def table():
    if TABLE.exists():  # our own cache, written below, so a normal load is fine
        return pd.read_pickle(TABLE)
    TABLE.parent.mkdir(exist_ok=True)
    df = load(RAW)
    df.to_pickle(TABLE)
    return df


def prior_from(val, p_val, rng):
    base = val["cheap_cost"] + val["helper_cost"]
    return Prior(
        base_cost_mean=base.mean(), base_cost_p99=np.quantile(base, 0.99),
        strong_cost_mean=val["strong_cost"].mean(), strong_cost_p99=np.quantile(val["strong_cost"], 0.99),
        scores=rng.permutation(p_val),
    )


def offline_threshold(val, p_val, frac):
    """Pick the threshold that would have spent exactly `frac` of the strong cost on validation."""
    order = np.argsort(-p_val)
    cum = np.cumsum(val["strong_cost"].to_numpy()[order])
    k = np.searchsorted(cum, frac * cum[-1])
    return p_val[order[min(k, len(order) - 1)]]


FAST = False  # set by --fast: only the main policies, one budget


def policies(thr):
    if FAST:
        return [CheapOnly(), RandomPaced(), FixedThreshold(thr), Paced(name="paced (frozen scorer)")]
    return [
        CheapOnly(),
        RandomPaced(),
        FixedThreshold(thr),
        Paced(name="paced (frozen scorer)"),
        Paced(learn="pseudo", name="paced + online small, escalated-only"),
        Paced(learn="pseudo", features="full", name="paced + online full, escalated-only"),
        Paced(learn="pseudo", features="full", audit=0.05, ipw=True, name="paced + online full, audit + IPW"),
        Paced(learn="true", features="full", audit=0.05, ipw=True, name="[upper bound] same with human labels"),
    ]


def split(df, rng, frac_train=0.4, frac_val=0.1):
    idx = rng.permutation(len(df))
    a, b = int(frac_train * len(df)), int((frac_train + frac_val) * len(df))
    return df.iloc[idx[:a]], df.iloc[idx[a:b]], df.iloc[idx[b:]]


def evaluate(stream, val, p_val, prior, seed, extra):
    rows = []
    for frac in FRACS:
        B = budget_for(stream, frac)
        thr = offline_threshold(val, p_val, frac)
        for pol in policies(thr):
            r = run(stream, pol, B, prior, seed=seed)
            rows.append({**extra, "budget_frac": frac, "seed": seed, **r})
        rows.append({**extra, "budget_frac": frac, "seed": seed, **oracle(stream, B)})
    return rows


def _in_distribution_job(df, seed):
    rng = np.random.default_rng(seed)
    tr, va, te = split(df, rng)
    sc = Scorer().fit(tr)
    p_va, p_te = sc.p_wrong(va), sc.p_wrong(te)
    cal = {"setting": "in-distribution", "seed": seed,
           "ece": ece(p_te, 1 - te.cheap_ok), "auroc": auroc(p_te, 1 - te.cheap_ok)}
    te = te.iloc[rng.permutation(len(te))[:4000]]
    stream = Stream.from_frame(te, sc.p_wrong(te))
    rows = evaluate(stream, va, p_va, prior_from(va, p_va, rng), seed, {"experiment": "in-distribution"})
    print(f"  in-distribution seed {seed} done", flush=True)
    return rows, cal


def _shift_job(df, held, seed, n_before=2000, n_after=2000):
    """Train on five domains. The stream starts with those, then switches to the unseen one."""
    src, tgt = df[df.domain != held], df[df.domain == held]
    rng = np.random.default_rng(seed)
    tr, va, te = split(src, rng)
    sc = Scorer().fit(tr)
    p_va = sc.p_wrong(va)
    p_te, p_tg = sc.p_wrong(te), sc.p_wrong(tgt)
    cal = {"setting": f"unseen: {held}", "seed": seed,
           "ece_source": ece(p_te, 1 - te.cheap_ok), "auroc_source": auroc(p_te, 1 - te.cheap_ok),
           "ece_unseen": ece(p_tg, 1 - tgt.cheap_ok), "auroc_unseen": auroc(p_tg, 1 - tgt.cheap_ok),
           "mean_p_wrong_unseen": p_tg.mean(), "true_wrong_rate_unseen": 1 - tgt.cheap_ok.mean()}
    before = te.iloc[rng.permutation(len(te))[:n_before]]
    after = tgt.iloc[rng.permutation(len(tgt))[:n_after]]
    sdf = pd.concat([before, after])
    shifted = np.r_[np.zeros(len(before), bool), np.ones(len(after), bool)]
    stream = Stream.from_frame(sdf, sc.p_wrong(sdf), shifted)
    rows = evaluate(stream, va, p_va, prior_from(va, p_va, rng), seed,
                    {"experiment": "shift", "unseen_domain": held})
    print(f"  shift -> {held} seed {seed} done", flush=True)
    return rows, cal


def _gather(results):
    rows, cal = [], []
    for r, c in results:
        rows += r
        cal.append(c)
    return rows, cal


def exp_in_distribution(df, seeds, jobs):
    return _gather(Parallel(n_jobs=jobs)(delayed(_in_distribution_job)(df, s) for s in seeds))


def exp_shift(df, seeds, jobs):
    return _gather(Parallel(n_jobs=jobs)(delayed(_shift_job)(df, h, s) for h in SHIFT_DOMAINS for s in seeds))


def exp_calibration_vs_ranking(df, seed=0):
    """Same ranking, worse calibration: does it matter? Distort scores with p -> p**k."""
    rng = np.random.default_rng(seed)
    tr, va, te = split(df, rng)
    sc = Scorer().fit(tr)
    p_va, p_te = sc.p_wrong(va), sc.p_wrong(te.iloc[:4000])
    te = te.iloc[:4000]
    rows = []
    for k in [1.0, 0.5, 2.0, 3.0]:
        # The deployed scorer drifts (k != 1) but the threshold was set on the original scale.
        stream = Stream.from_frame(te, p_te ** k)
        prior = prior_from(va, p_va ** k, rng)
        B = budget_for(stream, 0.2)
        thr = offline_threshold(va, p_va, 0.2)
        for pol in [FixedThreshold(thr), Paced(name="paced (frozen scorer)")]:
            r = run(stream, pol, B, prior, seed=seed)
            rows.append({"distortion_k": k, "ece": ece(p_te ** k, 1 - te.cheap_ok),
                         "auroc": auroc(p_te ** k, 1 - te.cheap_ok), **r})
    return rows


def figures(shift, ind):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["fixed threshold (offline)", "random (paced)", "paced (frozen scorer)",
             "paced + online full, escalated-only", "paced + online full, audit + IPW"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    s = shift[shift.budget_frac == 0.2]
    g = s.groupby(["unseen_domain", "policy"])
    spend = g.spend_over_budget.mean().unstack()[["fixed threshold (offline)", "paced (frozen scorer)"]]
    spend.plot.bar(ax=axes[0], rot=20)
    axes[0].axhline(1.0, color="k", lw=1, ls="--")
    axes[0].set_ylabel("money spent / budget (whole stream)")
    axes[0].set_title("How much of the budget gets used (budget = 20%)")
    axes[0].legend(fontsize=8, loc="lower left")
    acc = g.acc_shifted.mean().unstack()
    acc = acc[[n for n in names if n in acc.columns]]
    acc.plot.bar(ax=axes[1], rot=20)
    axes[1].set_ylabel("accuracy on the unseen domain")
    axes[1].set_title("Accuracy after the shift (budget = 20%)")
    axes[1].set_ylim(acc.min().min() - 0.05, acc.max().max() + 0.03)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "shift_budget_and_accuracy.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, sub in ind.groupby("policy"):
        m = sub.groupby("budget_frac").accuracy.mean()
        ax.plot(m.index, m.values, marker="o", label=name)
    ax.set_xlabel("budget (fraction of escalate-everything cost)")
    ax.set_ylabel("accuracy")
    ax.set_title("In-distribution: accuracy vs budget")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "in_distribution_accuracy.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fast", action="store_true",
                    help="~2 min: 1 seed, 20%% budget, main policies only (no online learners); writes results_fast/")
    ap.add_argument("--figures-only", action="store_true", help="redraw figures from results/*.csv")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    global OUT, FRACS, FAST
    seeds = [0] if (args.quick or args.fast) else [0, 1, 2, 3, 4]
    if args.fast:
        # Separate folder, so the fast run never overwrites the full 5-seed results.
        FAST, FRACS, OUT = True, [0.2], ROOT / "results_fast"
    OUT.mkdir(exist_ok=True)
    if args.figures_only:
        figures(pd.read_csv(OUT / "shift.csv"), pd.read_csv(OUT / "in_distribution.csv"))
        return
    df = table()

    print("experiment 1: in-distribution")
    rows, cal1 = exp_in_distribution(df, seeds, args.jobs)
    ind = pd.DataFrame(rows)
    ind.to_csv(OUT / "in_distribution.csv", index=False)

    print("experiment 2: shift to an unseen domain")
    rows, cal2 = exp_shift(df, seeds, args.jobs)
    shift = pd.DataFrame(rows)
    shift.to_csv(OUT / "shift.csv", index=False)
    pd.DataFrame(cal1).to_csv(OUT / "calibration_in_distribution.csv", index=False)
    pd.DataFrame(cal2).to_csv(OUT / "calibration_shift.csv", index=False)

    print("experiment 3: calibration vs ranking")
    pd.DataFrame(exp_calibration_vs_ranking(df)).to_csv(OUT / "calibration_vs_ranking.csv", index=False)

    figures(shift, ind)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
