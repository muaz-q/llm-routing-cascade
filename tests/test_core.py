import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rbcascade.data import extract_answer  # noqa: E402
from rbcascade.simulate import (CheapOnly, FixedThreshold, Paced, Prior, RandomPaced,  # noqa: E402
                                Stream, budget_for, oracle, run)


@pytest.mark.parametrize("resp,domain,want", [
    ("['C)']", "arc-challenge", "C"),
    ("['\\nA']", "mmlu", "A"),
    ("['B']", "hellaswag", "B"),
    ("['The correct answer is (D) because']", "mmlu", "D"),
    ("['Question: what is']", "mmlu", None),
    ("['48 + 24 = 72 clips.']", "grade-school-math", "72"),
    ("['She has $1,145 left.']", "grade-school-math", "1145"),
    ("['def f(): pass']", "mbpp", None),
])
def test_extract_answer(resp, domain, want):
    assert extract_answer(resp, domain) == want


def synthetic(n=3000, seed=0, shift_at=None):
    """A stream where the score really does predict cheap-model errors."""
    rng = np.random.default_rng(seed)
    wrong = rng.random(n) < 0.4
    score = np.clip(0.4 + 0.3 * (wrong - 0.4) + 0.2 * rng.standard_normal(n), 0.01, 0.99)
    df = pd.DataFrame({
        "agree_helper": np.where(rng.random(n) < 0.5, 1.0, 0.0),
        "cheap_ans": np.where(rng.random(n) < 0.95, "A", None),
        "cheap_resp": ["A"] * n, "prompt": ["q"] * n,
        "cheap_cost": rng.uniform(1e-4, 3e-4, n), "helper_cost": rng.uniform(1e-5, 5e-5, n),
        "strong_cost": rng.uniform(1e-3, 4e-3, n),
        "cheap_ok": (~wrong).astype(int), "strong_ok": (rng.random(n) < 0.85).astype(int),
        "pseudo_ok": (~wrong).astype(float),
    })
    shifted = np.zeros(n, bool)
    if shift_at is not None:
        shifted[shift_at:] = True
        df.loc[shift_at:, ["cheap_cost", "helper_cost", "strong_cost"]] *= 3  # costlier traffic
    stream = Stream.from_frame(df, score, shifted)
    base = df.cheap_cost + df.helper_cost
    prior = Prior(base.mean(), df.strong_cost.mean(), np.quantile(df.strong_cost, 0.99),
                  np.quantile(base, 0.99), rng.permutation(score))
    return df, stream, prior


ALL = [CheapOnly, RandomPaced, lambda: FixedThreshold(0.5), Paced,
       lambda: Paced(learn="pseudo", audit=0.05, ipw=True),
       lambda: Paced(learn="pseudo", features="full", audit=0.05, ipw=True)]


@pytest.mark.parametrize("make", ALL)
@pytest.mark.parametrize("frac", [0.05, 0.2, 0.6])
@pytest.mark.parametrize("shift_at", [None, 1500])
def test_hard_budget_never_exceeded(make, frac, shift_at):
    _, stream, prior = synthetic(shift_at=shift_at)
    B = budget_for(stream, frac)
    r = run(stream, make(), B, prior, seed=1)
    assert not r["violated"], r


def test_paced_spends_its_budget_and_beats_random():
    _, stream, prior = synthetic()
    B = budget_for(stream, 0.2)
    paced = run(stream, Paced(), B, prior)
    rnd = run(stream, RandomPaced(), B, prior)
    assert paced["spend_over_budget"] > 0.9
    assert paced["accuracy"] > rnd["accuracy"]


def test_fixed_threshold_does_not_use_a_bigger_budget():
    # A fixed threshold never looks at the budget: once it is not capped, more money buys nothing.
    _, stream, prior = synthetic(shift_at=1500)
    lo = run(stream, FixedThreshold(0.7), budget_for(stream, 0.6), prior)
    hi = run(stream, FixedThreshold(0.7), budget_for(stream, 1.0), prior)
    assert hi["escalation_rate"] == pytest.approx(lo["escalation_rate"], abs=0.02)
    assert hi["spend_over_budget"] < 0.5


def test_oracle_is_an_upper_bound():
    _, stream, prior = synthetic()
    B = budget_for(stream, 0.2)
    best = oracle(stream, B)["accuracy"]
    for make in ALL:
        assert run(stream, make(), B, prior)["accuracy"] <= best + 1e-9


def test_random_policy_cannot_see_labels_generated_with_the_same_seed():
    # Regression: run() once shared seed 0 with the data generator, so "random" picked exactly the wrong answers.
    _, stream, prior = synthetic(seed=0)
    esc = run(stream, RandomPaced(), budget_for(stream, 0.2), prior, seed=0, return_mask=True)
    assert abs((1 - stream.cheap_ok[esc]).mean() - (1 - stream.cheap_ok).mean()) < 0.06


def test_ipw_weights_audit_labels_by_inverse_audit_rate():
    _, stream, prior = synthetic(n=1500)
    pol = Paced(learn="pseudo", audit=0.1, ipw=True, refit_every=10**9)
    run(stream, pol, budget_for(stream, 0.2), prior)
    w = np.array(pol.lab_w)
    assert set(np.round(w, 6)) <= {1.0, 10.0}
    assert (w == 10.0).any() and (w == 1.0).any()


# ---- live pacer (no Ollama needed) ----
from rbcascade.live import LivePacer, p_wrong_from_logprobs  # noqa: E402


@pytest.mark.parametrize("seed", range(20))
def test_live_pacer_never_overspends(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 40))
    pacer = LivePacer(n, float(rng.uniform(0.05, 0.6)), 30, 200, rng.random(20))
    for p in rng.random(n + 5):  # including questions past the plan
        c = float(rng.uniform(15, 45))  # within 1.5x of the expected cheap price
        pacer.pay(c, strong=False)
        s = float(rng.uniform(100, 300))
        esc, _ = pacer.decide(p, strong_max=300)
        if esc:
            pacer.pay(s, strong=True)
    assert pacer.spent <= pacer.budget + 45 * 5  # only cheap calls past the plan can go over


def test_live_pacer_escalates_the_least_confident():
    rng = np.random.default_rng(0)
    scores = rng.random(200)
    pacer = LivePacer(200, 0.2, 10, 100, rng.random(50))
    esc_scores = []
    for p in scores:
        pacer.pay(10, strong=False)
        esc, _ = pacer.decide(p, 100)
        if esc:
            pacer.pay(100, strong=True)
            esc_scores.append(p)
    assert len(esc_scores) >= 30 and np.mean(esc_scores) > 0.75
    assert pacer.spent <= pacer.budget


def test_live_pacer_stops_when_broke():
    pacer = LivePacer(10, 0.0, 10, 100, [0.5] * 20)  # money for the cheap calls only
    pacer.pay(10, strong=False)
    esc, info = pacer.decide(0.99, 100)
    assert not esc and info["q"] == 0


def test_p_wrong_from_logprobs():
    sure = [{"token": "391", "logprob": -0.01}]
    unsure = [{"token": " ", "logprob": -9.0}, {"token": "4", "logprob": -1.5}, {"token": "41", "logprob": -0.5}]
    assert p_wrong_from_logprobs(sure) < 0.02
    assert 0.6 < p_wrong_from_logprobs(unsure) < 0.7  # the whitespace token is ignored
    assert p_wrong_from_logprobs([]) == 1.0


def test_strong_answer_cap_never_overspends():
    """With the answer length capped to what the money set aside can pay for, a session never overspends,
    even when every escalated answer runs to its full allowed length."""
    from rbcascade.live import LivePacer, strong_answer_cap
    rng = np.random.default_rng(3)
    for seed in range(30):
        rng = np.random.default_rng(seed)
        p = LivePacer(10, 0.4, 25.0, 150.0, list(rng.random(20)))
        for _ in range(10):
            prompt = int(rng.integers(30, 80))
            n_cheap = p.cheap_answer_cap(prompt, 0.5, 48)
            p.pay((prompt + n_cheap) * 0.5, strong=False)  # worst case: the cheap answer uses its full allowed length
            sp = prompt + 10
            esc, info = p.decide(float(rng.random()), (sp + 16) * 3.0)
            if esc:
                n = strong_answer_cap(info["strong_credits"], sp, 3.0, 200)
                assert n >= 16
                p.pay((sp + n) * 3.0, strong=True)  # worst case: the answer uses every allowed token
        assert p.spent <= p.budget + 1e-9


def test_strong_answer_cap_bounds():
    from rbcascade.live import strong_answer_cap
    assert strong_answer_cap(3000, 50, 3.0, 200) == 200
    assert strong_answer_cap(300, 50, 3.0, 200) == 50
    assert strong_answer_cap(10, 50, 3.0, 200) == 0
