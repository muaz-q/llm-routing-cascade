"""The demo as a web page: python app.py, then open http://localhost:8000

Four tabs:
  The idea       - what a cascade is and what we changed, in one picture
  Live cascade   - type a question; real local models answer and the pacer decides (Ollama)
  Shift replay   - FIXED vs PACED on 1,000 real RouterBench questions when the task type changes
  Findings       - the measured results (results/, results_signals/)

Everything runs on this laptop; no internet needed. Standard library server, no extra installs.
"""
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import live_demo as live  # noqa: E402
from rbcascade.live import prompt_tokens_upper, strong_answer_cap, LivePacer, ask, p_wrong_from_logprobs  # noqa: E402

PORT = 8000
LOCK = threading.Lock()  # one live session at a time
REPLAY_LOCK = threading.Lock()
STATE = {}


# ---------- live cascade ----------

def new_session(planned=10, frac=0.4):
    warm = live.warm_up()
    STATE.clear()
    STATE.update(warm=warm, pending=None, history=[],
                 pacer=LivePacer(planned, frac, warm["cheap_cost"], warm["strong_cost"], warm["scores"]))
    return session_view()


def session_view():
    p = STATE["pacer"]
    return {"budget": p.budget, "spent": p.spent, "done": p.done, "planned": p.planned,
            "fixed_thr": p.fixed_thr, "history": STATE["history"],
            "cheap": live.CHEAP, "strong": live.STRONG, "price": live.PRICE}


def ask_cheap(question):
    p = STATE["pacer"]
    t = time.time()
    n_cheap = p.cheap_answer_cap(prompt_tokens_upper(question), live.PRICE[live.CHEAP], live.CHEAP_MAX)
    r = ask(live.CHEAP, question, n_cheap, logprobs=True)
    cost = live.cost(live.CHEAP, r)
    p.pay(cost, strong=False)
    lps = r.get("logprobs") or []
    p_wrong = p_wrong_from_logprobs(lps)
    strong_prompt = r.get("prompt_eval_count", 60) + STATE["warm"]["strong_extra_prompt"]
    strong_max = (strong_prompt + live.STRONG_MAX) * live.PRICE[live.STRONG]
    left = p.left
    esc, info = p.decide(p_wrong, strong_max)
    thr = info["threshold"]
    tokens = [{"t": x["token"], "p": float(np.exp(x["logprob"]))} for x in lps if x["token"].strip()][:8]
    item = {"question": question, "cheap_answer": r["message"]["content"].strip(), "p_wrong": p_wrong,
            "cheap_cut": r.get("done_reason") == "length",
            "tokens": tokens, "cheap_cost": cost, "cheap_secs": time.time() - t,
            "q": info["q"], "threshold": None if not np.isfinite(thr) else thr,
            "threshold_kind": "never" if thr == np.inf else ("any" if thr == -np.inf else "value"),
            "safe": info["safe"], "escalate": esc, "fixed_would": bool(info["fixed"]),
            "left": left, "strong_answer": None, "strong_cost": 0.0,
            "strong_tokens": strong_answer_cap(info["strong_credits"], strong_prompt, live.PRICE[live.STRONG], live.STRONG_CAP)
                             if esc else live.STRONG_CAP}
    STATE["pending"] = item
    STATE["history"].append(item)
    return {"item": item, "session": session_view()}


def ask_strong(peek=False):
    item = STATE["pending"]
    if item is None:
        return {"error": "no question pending"}
    t = time.time()
    # escalated: the answer may be as long as the money set aside can pay for (never over budget);
    # compare mode (not charged): the full cap
    r = ask(live.STRONG, item["question"], item["strong_tokens"] if item["escalate"] and not peek else live.STRONG_CAP)
    cost = live.cost(live.STRONG, r)
    item["strong_answer"] = r["message"]["content"].strip()
    item["strong_secs"] = time.time() - t
    item["strong_cut"] = r.get("done_reason") == "length"
    if item["escalate"] and not peek:
        STATE["pacer"].pay(cost, strong=True)
        item["strong_cost"] = cost
    else:
        item["peek_cost"] = cost
    return {"item": item, "session": session_view()}


# ---------- RouterBench replay (same as demo.py) ----------

REPLAY_CACHE = {}


def replay(unseen="hellaswag", frac=0.2, n=500, seed=0):
    key = (unseen, frac, n, seed)
    if key in REPLAY_CACHE:
        return REPLAY_CACHE[key]
    from run_experiments import offline_threshold, prior_from, split, table
    from rbcascade.scorer import Scorer, auroc
    from rbcascade.simulate import FixedThreshold, Paced, Stream, budget_for, oracle, run
    df = table()
    src, tgt = df[df.domain != unseen], df[df.domain == unseen]
    rng = np.random.default_rng(seed)
    tr, va, te = split(src, rng)
    sc = Scorer().fit(tr)
    p_va = sc.p_wrong(va)
    before = te.iloc[rng.permutation(len(te))[:n]]
    after = tgt.iloc[rng.permutation(len(tgt))[:n]]
    sdf = pd.concat([before, after]).reset_index(drop=True)
    shifted = np.r_[np.zeros(len(before), bool), np.ones(len(after), bool)]
    stream = Stream.from_frame(sdf, sc.p_wrong(sdf), shifted)
    B = budget_for(stream, frac)
    prior = prior_from(va, p_va, rng)
    thr = offline_threshold(va, p_va, frac)
    fixed = run(stream, FixedThreshold(thr), B, prior, return_mask=True)
    paced = run(stream, Paced(), B, prior, return_mask=True)
    orc = oracle(stream, B)

    def summ(mask):
        ok = np.where(mask, stream.strong_ok, stream.cheap_ok)
        return {"acc": float(ok.mean()), "acc_after": float(ok[shifted].mean()), "acc_before": float(ok[~shifted].mean()),
                "used": float((stream.base_cost + mask * stream.strong_cost).sum() / B),
                "esc_after": float(mask[shifted].mean()), "esc_before": float(mask[~shifted].mean())}

    cheap = stream.cheap_ok
    out = {
        "unseen": unseen, "frac": frac, "n_before": len(before), "budget": B, "threshold": float(thr),
        "auroc_known": float(auroc(sc.p_wrong(te), 1 - te.cheap_ok)),
        "auroc_unseen": float(auroc(sc.p_wrong(tgt), 1 - tgt.cheap_ok)),
        "trained_on": sorted(src.domain.unique().tolist()), "n_train": len(tr),
        "domain": sdf.domain.tolist(), "p": np.round(stream.p_base, 3).tolist(),
        "cheap_ok": cheap.astype(int).tolist(), "strong_ok": stream.strong_ok.astype(int).tolist(),
        "fixed": fixed.astype(int).tolist(), "paced": paced.astype(int).tolist(),
        "spent_fixed": np.round(np.cumsum(stream.base_cost + fixed * stream.strong_cost) / B, 4).tolist(),
        "spent_paced": np.round(np.cumsum(stream.base_cost + paced * stream.strong_cost) / B, 4).tolist(),
        "summary": {"cheap": {"acc": float(cheap.mean()), "acc_after": float(cheap[shifted].mean()),
                              "used": float(stream.base_cost.sum() / B)},
                    "fixed": summ(fixed), "paced": summ(paced),
                    "oracle": {"acc": float(orc["accuracy"]), "acc_after": float(orc["acc_shifted"])}},
    }
    REPLAY_CACHE[key] = out
    return out


# ---------- findings ----------

def findings():
    res = ROOT / "results"
    s = pd.read_csv(res / "shift.csv")
    s = s[s.budget_frac == 0.2]
    pol = {"cheap only": "cheap", "fixed threshold (offline)": "fixed", "paced (frozen scorer)": "paced",
           "random (paced)": "random", "oracle": "oracle"}
    g = s[s.policy.isin(pol)].groupby(["unseen_domain", "policy"])[["acc_shifted", "spend_over_budget", "esc_rate_shifted"]].mean()
    shift = {}
    for (dom, p), row in g.iterrows():
        shift.setdefault(dom, {})[pol[p]] = {"acc": row.acc_shifted, "used": row.spend_over_budget, "esc": row.esc_rate_shifted}
    c = pd.read_csv(res / "calibration_shift.csv")
    c["dom"] = c.setting.str.replace("unseen: ", "", regex=False)
    au = c.groupby("dom")[["auroc_source", "auroc_unseen"]].mean()
    cal = pd.read_csv(res / "calibration_vs_ranking.csv")
    calib = []
    for k, grp in cal.groupby("distortion_k", sort=True):
        r = {p: grp[grp.policy == p] for p in ("fixed threshold (offline)", "paced (frozen scorer)")}
        calib.append({"k": k, "ece": grp.ece.iloc[0], "auroc": grp.auroc.iloc[0],
                      "fixed": r["fixed threshold (offline)"].accuracy.iloc[0],
                      "fixed_used": r["fixed threshold (offline)"].spend_over_budget.iloc[0],
                      "paced": r["paced (frozen scorer)"].accuracy.iloc[0]})
    out = {"shift": shift, "auroc": {d: {"known": r.auroc_source, "unseen": r.auroc_unseen} for d, r in au.iterrows()},
           "calib": calib, "signals": None}
    sig = ROOT / "results_signals"
    if (sig / "auroc.csv").exists():
        a = pd.read_csv(sig / "auroc.csv")
        out["signals"] = {"auroc": a.to_dict(orient="records")}
        if (sig / "pacing_shift.csv").exists():
            p = pd.read_csv(sig / "pacing_shift.csv")
            out["signals"]["pacing"] = p.groupby(["signal", "policy"])[["acc_shifted", "spend"]].mean().reset_index().to_dict(orient="records")
        if (sig / "accuracy.csv").exists():
            out["signals"]["accuracy"] = pd.read_csv(sig / "accuracy.csv").to_dict(orient="records")
    return clean(out)


def clean(x):
    """NaN is not valid JSON; send null instead."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


# ---------- server ----------

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj, code=200, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                return self.send((ROOT / "web" / "index.html").read_bytes(), ctype="text/html; charset=utf-8")
            if u.path == "/api/findings":
                return self.send(findings())
            if u.path == "/api/replay":
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                with REPLAY_LOCK:
                    return self.send(replay(q.get("unseen", "hellaswag"), float(q.get("budget", 0.2))))
            if u.path == "/api/session":
                with LOCK:
                    return self.send(session_view() if STATE else new_session())
            self.send({"error": "not found"}, 404)
        except Exception as e:  # show the reason in the page instead of a silent failure
            self.send({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            with LOCK:
                if u.path == "/api/reset":
                    return self.send(new_session(int(body.get("planned", 10)), float(body.get("frac", 0.4))))
                if not STATE:
                    new_session()
                if u.path == "/api/cheap":
                    return self.send(ask_cheap(str(body["question"])[:2000]))
                if u.path == "/api/strong":
                    return self.send(ask_strong(bool(body.get("peek"))))
            self.send({"error": "not found"}, 404)
        except OSError:
            self.send({"error": "Ollama is not answering on localhost:11434. Start the Ollama app and try again."}, 503)
        except Exception as e:
            self.send({"error": f"{type(e).__name__}: {e}"}, 500)


def prepare_replay():
    with REPLAY_LOCK:
        try:
            replay()
        except Exception as e:  # the tab will show the error when clicked
            print("replay warm-up failed:", e)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://localhost:{PORT}"
    print(f"Demo running at {url}  (Ctrl+C to stop)")
    # Prepare the default replay now, so tab 3 is instant when someone clicks it.
    threading.Thread(target=prepare_replay, daemon=True).start()
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
