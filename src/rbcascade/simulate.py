"""Replay a stream of queries through a cascade policy under a hard total budget.

Every query is answered by the cheap model (and the helper, for the agreement
signal); that "base" cost is always paid. The policy then decides whether to
escalate to the strong model. Costs and correctness come from RouterBench, so
nothing is called live.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from .scorer import all_features, dense_features


@dataclass
class Stream:
    base_cost: np.ndarray    # cheap + helper cost, always paid
    strong_cost: np.ndarray  # paid only on escalation
    cheap_ok: np.ndarray
    strong_ok: np.ndarray
    pseudo_wrong: np.ndarray  # 1 - (strong agrees with cheap); NaN where answers can't be compared
    p_base: np.ndarray        # offline scorer's P(cheap wrong)
    z: np.ndarray             # small inputs to the online correction model
    shifted: np.ndarray       # True for queries from the unseen domain
    x_full: object = None     # z plus the hashed text, for the "full" online model

    @classmethod
    def from_frame(cls, df, p_base, shifted=None):
        p = np.clip(p_base, 1e-4, 1 - 1e-4)
        z = np.column_stack([np.log(p / (1 - p)), dense_features(df)])
        x_full = sp.hstack([sp.csr_matrix(z), all_features(df)]).tocsr()
        return cls(
            base_cost=(df["cheap_cost"] + df["helper_cost"]).to_numpy(),
            strong_cost=df["strong_cost"].to_numpy(),
            cheap_ok=df["cheap_ok"].to_numpy(),
            strong_ok=df["strong_ok"].to_numpy(),
            pseudo_wrong=1 - df["pseudo_ok"].to_numpy(dtype=float),
            p_base=p,
            z=z,
            shifted=np.zeros(len(df), bool) if shifted is None else np.asarray(shifted),
            x_full=x_full,
        )

    def __len__(self):
        return len(self.base_cost)


@dataclass
class Prior:
    """What the system knows before the stream starts (from source data)."""
    base_cost_mean: float
    strong_cost_mean: float
    strong_cost_p99: float
    base_cost_p99: float
    scores: np.ndarray  # source-validation scores, to warm-start the pacing window


def budget_for(stream, frac):
    """Pay for every cheap call, plus `frac` of what escalating everything would cost."""
    return stream.base_cost.sum() + frac * stream.strong_cost.sum()


class Policy:
    name = "policy"
    paced = False

    def reset(self, stream, prior, rng):
        self.stream, self.prior, self.rng = stream, prior, rng

    def want(self, i, q_target):
        raise NotImplementedError

    def observe(self, i, escalated):
        pass


class CheapOnly(Policy):
    name = "cheap only"

    def want(self, i, q_target):
        return False


class RandomPaced(Policy):
    name = "random (paced)"

    def want(self, i, q_target):
        return self.rng.random() < q_target


class FixedThreshold(Policy):
    """FrugalGPT-style: one threshold learned offline to meet the budget on average."""
    name = "fixed threshold (offline)"

    def __init__(self, thr):
        self.thr = thr

    def want(self, i, q_target):
        return self.stream.p_base[i] >= self.thr


class Paced(Policy):
    """Escalate the queries in the top-q of recent scores, where q is re-solved from
    the money left. Optionally keeps learning online from the strong model's answers."""

    paced = True

    def __init__(self, learn=None, audit=0.0, ipw=False, features="small", window=300, refit_every=100,
                 min_labels=60, keep_last=800, name=None):
        assert learn in (None, "pseudo", "true") and features in ("small", "full")
        self.learn, self.audit, self.ipw, self.features = learn, audit, ipw, features
        self.keep_last = keep_last
        self.window, self.refit_every, self.min_labels = window, refit_every, min_labels
        self.name = name or "paced"

    def reset(self, stream, prior, rng):
        super().reset(stream, prior, rng)
        self.scores = stream.p_base.copy()
        self.recent = deque(prior.scores[-self.window:], maxlen=self.window)
        self.recent_idx = deque(maxlen=self.window)
        self.lab_idx, self.lab_y, self.lab_w = [], [], []
        self.model = None
        self.since_fit = 0

    def _threshold(self, q):
        if q <= 0:
            return np.inf
        if q >= 1:
            return -np.inf
        return np.quantile(np.fromiter(self.recent, float), 1 - q)

    def want(self, i, q_target):
        s = self.scores[i]
        thr = self._threshold(q_target)
        self._last_above = s >= thr
        self.recent.append(s)
        self.recent_idx.append(i)
        if self._last_above:
            return True
        return self.audit > 0 and self.rng.random() < self.audit

    def observe(self, i, escalated):
        if self.learn is None or not escalated:
            return
        y = self.stream.pseudo_wrong[i] if self.learn == "pseudo" else 1 - self.stream.cheap_ok[i]
        if np.isnan(y):
            return
        # Propensity of seeing this label: 1 above the threshold, `audit` below it.
        w = 1.0 if (self._last_above or not self.ipw) else 1.0 / self.audit
        self.lab_idx.append(i)
        self.lab_y.append(y)
        self.lab_w.append(w)
        self.since_fit += 1
        if self.since_fit >= self.refit_every and len(self.lab_y) >= self.min_labels:
            self._refit()

    def _refit(self):
        self.since_fit = 0
        # Learn only from the most recent labels, so the model follows the current traffic.
        idx, y, w = self.lab_idx[-self.keep_last:], np.array(self.lab_y[-self.keep_last:]), self.lab_w[-self.keep_last:]
        if y.min() == y.max():
            return
        X = self.stream.z if self.features == "small" else self.stream.x_full
        m = LogisticRegression(C=1.0 if self.features == "small" else 0.3, max_iter=1000)
        m.fit(X[idx], y, sample_weight=np.array(w))
        self.model = m
        self.scores = m.predict_proba(X)[:, 1]
        # Re-score the pacing window so the threshold lives on the new scale.
        self.recent = deque((self.scores[j] for j in self.recent_idx), maxlen=self.window)


def run(stream, policy, budget, prior, seed=0, return_mask=False):
    """Replay the stream. The hard guard is shared by every policy: never escalate
    unless, after paying a pessimistic strong cost, the cheap calls for every
    remaining query are still affordable."""
    # Own random stream, so a policy's coin flips can never line up with
    # whatever generator produced the data or the split.
    rng = np.random.default_rng([seed, 0x5EED])
    policy.reset(stream, prior, rng)
    n = len(stream)
    spent = 0.0
    esc = np.zeros(n, bool)
    blocked = 0
    base_seen = deque([prior.base_cost_mean], maxlen=2000)
    strong_seen = deque([prior.strong_cost_mean], maxlen=2000)
    strong_hi = prior.strong_cost_p99
    base_hi = prior.base_cost_p99

    for i in range(n):
        spent += stream.base_cost[i]
        base_seen.append(stream.base_cost[i])
        # Reserve for future cheap calls at a pessimistic rate learned from recent
        # traffic, not the source estimate: a new domain can have longer prompts (GSM8K does).
        if i % 50 == 0:
            recent = np.fromiter(base_seen, float)[-500:]
            base_hi = max(prior.base_cost_p99, np.quantile(recent, 0.9) if len(recent) > 50 else 0.0)
        left = n - i - 1
        remaining = budget - spent
        base_est, strong_est = np.mean(base_seen), np.mean(strong_seen)
        q = (remaining - left * base_est) / ((left + 1) * strong_est)
        q = float(np.clip(q, 0.0, 1.0))

        if policy.want(i, q):
            if remaining - strong_hi >= left * base_hi:
                esc[i] = True
                spent += stream.strong_cost[i]
                strong_seen.append(stream.strong_cost[i])
                strong_hi = max(strong_hi, stream.strong_cost[i])
            else:
                blocked += 1
        policy.observe(i, esc[i])

    final_ok = np.where(esc, stream.strong_ok, stream.cheap_ok)
    sh = stream.shifted
    if return_mask:
        return esc
    return {
        "policy": policy.name,
        "accuracy": final_ok.mean(),
        "acc_shifted": final_ok[sh].mean() if sh.any() else np.nan,
        "acc_before_shift": final_ok[~sh].mean() if (~sh).any() and sh.any() else np.nan,
        "spend_over_budget": spent / budget,
        "violated": bool(spent > budget + 1e-12),
        "escalation_rate": esc.mean(),
        "esc_rate_shifted": esc[sh].mean() if sh.any() else np.nan,
        "blocked_by_guard": blocked,
        "unspent_frac": max(budget - spent, 0.0) / budget,
    }


def oracle(stream, budget):
    """Upper bound: knows every answer and escalates the best rescues per dollar first."""
    free = budget - stream.base_cost.sum()
    gain = stream.strong_ok - stream.cheap_ok
    order = np.argsort(-gain / np.maximum(stream.strong_cost, 1e-12))
    esc = np.zeros(len(stream), bool)
    for i in order:
        if gain[i] <= 0:
            break
        if stream.strong_cost[i] <= free:
            esc[i] = True
            free -= stream.strong_cost[i]
    final_ok = np.where(esc, stream.strong_ok, stream.cheap_ok)
    sh = stream.shifted
    return {"policy": "oracle", "accuracy": final_ok.mean(),
            "acc_shifted": final_ok[sh].mean() if sh.any() else np.nan,
            "spend_over_budget": (budget - free) / budget, "violated": False,
            "escalation_rate": esc.mean()}
