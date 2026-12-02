"""Live demo: watch two cascades spend the same budget while the questions change type.

    python demo.py                              # unseen type = hellaswag, budget 20%
    python demo.py --unseen winogrande --budget 0.3 --n 400

It trains the confidence scorer on five task types, then streams questions:
first from those five, then from the sixth type the scorer has never seen.
Two cascades run side by side on the same questions and the same budget:
  FIXED  - FrugalGPT-style: one confidence threshold chosen in advance
  PACED  - ours: escalates the least-confident questions at whatever rate the money left allows
All answers and prices are real (RouterBench); nothing is called live.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from run_experiments import SHIFT_DOMAINS, offline_threshold, prior_from, split, table  # noqa: E402
from rbcascade.scorer import Scorer, auroc  # noqa: E402
from rbcascade.simulate import FixedThreshold, Paced, Stream, budget_for, oracle, run  # noqa: E402

LINE = "-" * 96


def short(text, n):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--unseen", default="hellaswag", choices=SHIFT_DOMAINS)
    ap.add_argument("--budget", type=float, default=0.2, help="fraction of escalate-everything cost")
    ap.add_argument("--n", type=int, default=500, help="questions before and after the shift")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast", action="store_true", help="no pauses while printing")
    args = ap.parse_args()
    pause = 0 if args.fast else 0.04

    print(LINE)
    print("STEP 1  Train the confidence scorer on five task types (labelled data, done once, offline)")
    df = table()
    src, tgt = df[df.domain != args.unseen], df[df.domain == args.unseen]
    rng = np.random.default_rng(args.seed)
    tr, va, te = split(src, rng)
    t0 = time.time()
    sc = Scorer().fit(tr)
    p_va = sc.p_wrong(va)
    print(f"        trained on {len(tr):,} questions from: {', '.join(sorted(src.domain.unique()))}  ({time.time() - t0:.0f}s)")
    print(f"        how well it ranks wrong answers (AUROC, 0.5 = coin flip): "
          f"known types {auroc(sc.p_wrong(te), 1 - te.cheap_ok):.2f}, "
          f"unseen type '{args.unseen}' {auroc(sc.p_wrong(tgt), 1 - tgt.cheap_ok):.2f}")

    before = te.iloc[rng.permutation(len(te))[: args.n]]
    after = tgt.iloc[rng.permutation(len(tgt))[: args.n]]
    sdf = pd.concat([before, after]).reset_index(drop=True)
    shifted = np.r_[np.zeros(len(before), bool), np.ones(len(after), bool)]
    stream = Stream.from_frame(sdf, sc.p_wrong(sdf), shifted)
    B = budget_for(stream, args.budget)
    prior = prior_from(va, p_va, rng)

    fixed = run(stream, FixedThreshold(offline_threshold(va, p_va, args.budget)), B, prior, return_mask=True)
    paced = run(stream, Paced(), B, prior, return_mask=True)
    base = stream.base_cost
    spent_f = np.cumsum(base + fixed * stream.strong_cost)
    spent_p = np.cumsum(base + paced * stream.strong_cost)

    print(LINE)
    print(f"STEP 2  Stream {len(before)} questions of known types, then {len(after)} '{args.unseen}' questions")
    print(f"        Hard budget: ${B:.4f}  (= every cheap call + {args.budget:.0%} of what sending everything to GPT-4 would cost)")
    print(f"        cheap = Mixtral-8x7B (+ Mistral-7B second opinion), strong = GPT-4")
    print(LINE)
    print(f"{'#':>5}  {'task type':<18} {'P(cheap wrong)':>14} | {'FIXED esc':>9} {'budget used':>11} | {'PACED esc':>9} {'budget used':>11}")
    step = max(1, len(stream) // 30)
    last = -1  # index of the previously printed row
    for i in range(len(stream)):
        if i == len(before):
            print(f"{'':>5}  >>>>> SHIFT: from here on every question is '{args.unseen}', a type the scorer never saw <<<<<")
        if i % step == 0 or i == len(stream) - 1:
            f_esc = fixed[last + 1: i + 1].sum()
            p_esc = paced[last + 1: i + 1].sum()
            last = i
            print(f"{i + 1:>5}  {short(sdf.domain[i], 18):<18} {stream.p_base[i]:>14.2f} | "
                  f"{f'+{f_esc}':>9} {spent_f[i] / B:>10.0%} | {f'+{p_esc}':>9} {spent_p[i] / B:>10.0%}")
            time.sleep(pause)
    print(f"{'':>5}  ('esc' = how many questions were sent to GPT-4 since the previous line)")

    def summary(mask):
        ok = np.where(mask, stream.strong_ok, stream.cheap_ok)
        spent = (base + mask * stream.strong_cost).sum()
        return ok.mean(), ok[shifted].mean(), spent / B, mask[shifted].mean()

    orc = oracle(stream, B)
    print(LINE)
    print("STEP 3  Result on these questions")
    print(f"        {'policy':<26}{'accuracy':>10}{'after shift':>13}{'budget used':>13}{'escalated after shift':>23}")
    cheap_ok = stream.cheap_ok
    print(f"        {'cheap model only':<26}{cheap_ok.mean():>10.3f}{cheap_ok[shifted].mean():>13.3f}"
          f"{base.sum() / B:>13.0%}{0:>23.0%}")
    for name, mask in [("FIXED threshold (offline)", fixed), ("PACED (ours)", paced)]:
        a, a_s, u, e = summary(mask)
        print(f"        {name:<26}{a:>10.3f}{a_s:>13.3f}{u:>13.0%}{e:>23.0%}")
    print(f"        {'oracle (knows answers)':<26}{orc['accuracy']:>10.3f}{orc['acc_shifted']:>13.3f}"
          f"{orc['spend_over_budget']:>13.0%}{'':>23}")
    a_f, a_p = summary(fixed)[1], summary(paced)[1]
    print(f"\n        After the shift PACED is {100 * (a_p - a_f):+.1f} points vs FIXED, and neither went over budget: "
          f"{'yes' if spent_f[-1] <= B and spent_p[-1] <= B else 'NO'}")

    print(LINE)
    print("STEP 4  Three real decisions PACED made after the shift")
    idx = np.flatnonzero(shifted)
    picks = [i for i in idx if paced[i] and not stream.cheap_ok[i] and stream.strong_ok[i]][:1] \
        + [i for i in idx if not paced[i] and stream.cheap_ok[i]][:1] \
        + [i for i in idx if paced[i] and stream.cheap_ok[i]][:1]
    for i in picks:
        r = sdf.iloc[i]
        verdict = ("GPT-4 fixed a wrong answer" if paced[i] and not r.cheap_ok and r.strong_ok
                   else "kept the cheap answer, which was right" if not paced[i] and r.cheap_ok
                   else "escalated, but the cheap answer was already right (money spent for nothing)")
        print(f"  Q: {short(r.prompt, 90)}")
        said = r.cheap_ans if isinstance(r.cheap_ans, str) else "(no clear answer)"
        print(f"     cheap said {said:<6} P(wrong)={stream.p_base[i]:.2f}  "
              f"{'-> ESCALATED, GPT-4 said ' + str(r.strong_ans) if paced[i] else '-> kept cheap answer'}")
        print(f"     {verdict}\n")
    print(LINE)


if __name__ == "__main__":
    main()
