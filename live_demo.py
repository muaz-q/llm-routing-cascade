"""Live demo with real models: type a question, watch the cascade decide.

    ollama pull qwen2.5:0.5b          # once; llama3.2 must also be pulled
    python live_demo.py               # type your own questions
    python live_demo.py --auto        # runs the built-in questions (answers known, so it can mark them)

cheap  = qwen2.5:0.5b (local)   strong = llama3.2 3B (local), 6x the size, so 6x the price per token
Confidence = the cheap model's own token probabilities (one call, no second model).
Prices are illustrative: 1 credit = 1 token of a 1B-parameter model.
Commands while running:  auto | compare | stats | quit
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rbcascade.live import prompt_tokens_upper, strong_answer_cap, LivePacer, ask, p_wrong_from_logprobs  # noqa: E402

CHEAP, STRONG = "qwen2.5:0.5b", "llama3.2"
PRICE = {CHEAP: 0.5, STRONG: 3.0}  # credits per token = model size in billions of parameters
CHEAP_MAX = 48  # answer-length cap for the cheap model, so every call has a known maximum price
# The strong answer cap follows the money: it may use as many tokens as the budget can still pay for,
# up to STRONG_CAP. It is only called if at least STRONG_MIN tokens are affordable.
STRONG_MIN, STRONG_CAP = 16, 200
STRONG_MAX = STRONG_MIN  # the price the safety guard checks: the cheapest useful strong call
SEED_FILE = ROOT / "data" / "live_seed.json"
LINE = "-" * 78

# Warm-up questions: only the cheap model's confidence on them is used, to start the pacing window
# and to fix the FIXED rule's threshold in advance (exactly what an offline threshold does).
SEED = [
    "What is the capital of Japan?", "What is 9 + 6?", "What is 14 * 12?", "Who wrote Hamlet?",
    "What gas do plants absorb from the air? A) oxygen B) carbon dioxide C) nitrogen D) helium",
    "How many legs does a spider have?", "What is 1001 - 387?", "What is the chemical symbol for gold?",
    "A train travels 60 km in 45 minutes. What is its speed in km per hour?",
    "Which planet is closest to the Sun? A) Venus B) Earth C) Mercury D) Mars",
    "What is the square root of 196?", "In which year did World War II end?",
    "Tom has 3 boxes of 12 pencils and gives away 7. How many pencils are left?",
    "Which is heavier, a kilogram of feathers or a kilogram of iron? A) feathers B) iron C) same",
    "What is 15% of 240?", "Who painted the Mona Lisa?",
    "If you put ice in a warm room, what happens? A) it grows B) it melts C) it turns to gas instantly",
    "What is the largest ocean on Earth?", "What is 2 to the power 10?",
    "A shirt costs 800 rupees after a 20% discount. What was the original price?",
]

# Built-in questions for --auto, with the right answer so the screen can mark them.
AUTO = [
    ("What is the capital of France?", "paris"),
    ("What is 23 * 17?", "391"),
    ("Which of these is a mammal? A) shark B) dolphin C) trout D) octopus", "b"),
    ("A farmer has 17 sheep. All but 9 run away. How many sheep are left?", "9"),
    ("If 3 pens cost 45 rupees, how much do 7 pens cost?", "105"),
    ("What is the boiling point of water at sea level in Fahrenheit?", "212"),
    ("She dropped the glass on the stone floor. What most likely happened next? "
     "A) It bounced back up B) It shattered C) It started to float D) It turned into sand", "b"),
    ("Riya is taller than Sam. Sam is taller than Ana. Who is the shortest? A) Riya B) Sam C) Ana", "c"),
    ("What is 12.5% of 640?", "80"),
    ("How many minutes are there in 3.5 hours?", "210"),
]


def cost(model, r):
    return (r.get("prompt_eval_count", 0) + r.get("eval_count", 0)) * PRICE[model]


def bar(p, width=20):
    n = round(p * width)
    return "#" * n + "." * (width - n)


def warm_up():
    """Cheap-model confidence on the warm-up questions, the average price of each model, and how many
    more prompt tokens the strong model's template uses (cached after the first run)."""
    if SEED_FILE.exists():
        d = json.loads(SEED_FILE.read_text())
        if d.get("models") == [CHEAP, STRONG] and len(d["scores"]) == len(SEED):
            return d
    print(f"Warming up: {len(SEED)} practice questions to the cheap model, 5 to the strong one (first run only, ~1 min)...")
    scores, cheap_costs, strong_costs, extra = [], [], [], []
    for i, q in enumerate(SEED):
        r = ask(CHEAP, q, CHEAP_MAX, logprobs=True)
        scores.append(p_wrong_from_logprobs(r.get("logprobs") or []))
        cheap_costs.append(cost(CHEAP, r))
        if i % 4 == 0:
            r2 = ask(STRONG, q, STRONG_MAX)
            strong_costs.append(cost(STRONG, r2))
            extra.append(r2.get("prompt_eval_count", 0) - r.get("prompt_eval_count", 0))
    d = {"models": [CHEAP, STRONG], "scores": scores, "cheap_cost": sum(cheap_costs) / len(cheap_costs),
         "strong_cost": sum(strong_costs) / len(strong_costs), "strong_extra_prompt": max(extra) + 5}
    SEED_FILE.parent.mkdir(exist_ok=True)
    SEED_FILE.write_text(json.dumps(d))
    return d


def is_right(answer, truth):
    a = answer.lower().replace(",", "")
    if len(truth) == 1:  # a multiple-choice letter
        return a[:1] == truth or f"{truth})" in a or a.startswith(f"({truth}")
    return truth in a


def handle(q, pacer, warm, stats, compare, truth=None):
    print(LINE)
    print(f"Q: {q}")
    t = time.time()
    r = ask(CHEAP, q, pacer.cheap_answer_cap(prompt_tokens_upper(q), PRICE[CHEAP], CHEAP_MAX), logprobs=True)
    c_cheap = cost(CHEAP, r)
    pacer.pay(c_cheap, strong=False)
    cheap_ans = r["message"]["content"].strip()
    p = p_wrong_from_logprobs(r.get("logprobs") or [])
    print(f"  1. cheap model ({CHEAP}) says: {cheap_ans[:120]!r}   [{time.time() - t:.1f}s, {c_cheap:.0f} credits]")
    print(f"  2. its confidence: P(wrong) = {p:.2f}  [{bar(p)}]")

    # Worst case for the strong call: a longer prompt template than the cheap model's, plus the full answer cap.
    strong_max = (r.get("prompt_eval_count", 60) + warm["strong_extra_prompt"] + STRONG_MAX) * PRICE[STRONG]
    esc, info = pacer.decide(p, strong_max)
    thr = info["threshold"]
    thr_txt = ("never (no money to spare)" if thr == float("inf")
               else "any P(wrong)" if thr == -float("inf") else f"P(wrong) >= {thr:.2f}")
    print(f"  3. PACED rule: money allows escalating ~{info['q']:.0%} of the questions left -> escalate if {thr_txt}"
          + ("" if info["safe"] or p < thr else "  (blocked: would not leave enough for the cheap calls still owed)"))
    print(f"     (a FIXED threshold of {pacer.fixed_thr:.2f}, set before the session, would "
          f"{'ESCALATE' if info['fixed'] else 'keep it'})")

    final, strong_ans = cheap_ans, None
    if esc or compare:
        t = time.time()
        prompt = r.get("prompt_eval_count", 60) + warm["strong_extra_prompt"]
        n = strong_answer_cap(info["strong_credits"], prompt, PRICE[STRONG], STRONG_CAP) if esc else STRONG_CAP
        r2 = ask(STRONG, q, n)
        strong_ans = r2["message"]["content"].strip()
        c_strong = cost(STRONG, r2)
        if esc:
            pacer.pay(c_strong, strong=True)
            stats["strong_spent"] += c_strong
            final = strong_ans
            print(f"  4. ESCALATED -> strong model ({STRONG}) says: {strong_ans[:120]!r}   "
                  f"[{time.time() - t:.1f}s, {c_strong:.0f} credits]")
        else:
            print(f"  4. kept the cheap answer.  (compare mode, not charged: {STRONG} would say {strong_ans[:80]!r})")
    else:
        print("  4. kept the cheap answer, no extra cost")

    stats["n"] += 1
    stats["esc"] += esc
    stats["fixed"] += info["fixed"]
    if truth is not None:
        ok = is_right(final, truth)
        stats["known"] += 1
        stats["right"] += ok
        stats["cheap_right"] += is_right(cheap_ans, truth)
        print(f"     correct answer: {truth.upper()}  ->  final answer is {'RIGHT' if ok else 'WRONG'}")
    print(f"  budget: {pacer.spent:,.0f} / {pacer.budget:,.0f} credits used [{bar(min(1, pacer.spent / pacer.budget), 30)}]"
          f"  question {pacer.done} of ~{pacer.planned}")


def show_stats(pacer, stats):
    print(LINE)
    print(f"questions: {stats['n']}   escalated: {stats['esc']}   "
          f"budget used: {pacer.spent:,.0f} of {pacer.budget:,.0f} credits ({pacer.spent / pacer.budget:.0%})")
    if stats["known"]:
        print(f"on questions with a known answer: cheap alone {stats['cheap_right']}/{stats['known']} right, "
              f"cascade {stats['right']}/{stats['known']} right")
    print(f"never over budget: {'yes' if pacer.spent <= pacer.budget else 'NO'}")
    if stats["n"]:
        # The fixed rule pays the same cheap calls, plus a strong call for every question over its threshold.
        cheap_total = pacer.spent - stats["strong_spent"]
        fixed_cost = cheap_total + stats["fixed"] * pacer.avg_strong
        print(f"FIXED threshold, same questions: would have escalated {stats['fixed']}, about {fixed_cost:,.0f} credits "
              f"({fixed_cost / pacer.budget:.0%} of the budget; it never looks at the money)")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true", help="run the built-in questions, then stop")
    ap.add_argument("--questions", type=int, default=10, help="how many questions the budget is planned for")
    ap.add_argument("--budget", type=float, default=0.4, help="budget = cheap calls + this share of escalating everything")
    ap.add_argument("--compare", action="store_true", help="also show the strong answer when not escalating (not charged)")
    args = ap.parse_args()

    try:
        warm = warm_up()
    except OSError:
        sys.exit("Ollama is not answering on localhost:11434. Start the Ollama app, then run this again.")
    pacer = LivePacer(args.questions, args.budget, warm["cheap_cost"], warm["strong_cost"], warm["scores"])
    stats = dict(n=0, esc=0, fixed=0, strong_spent=0.0, known=0, right=0, cheap_right=0)
    compare = args.compare

    print(LINE)
    print(f"cheap = {CHEAP} (0.5B, {PRICE[CHEAP]} credits/token)   strong = {STRONG} (3B, {PRICE[STRONG]} credits/token)")
    print(f"hard budget = {pacer.budget:,.0f} credits for ~{args.questions} questions "
          f"(every cheap call + {args.budget:.0%} of escalating everything)")

    if args.auto:
        for q, truth in AUTO[: args.questions]:
            handle(q, pacer, warm, stats, compare, truth)
        show_stats(pacer, stats)
        return

    print("Type a question (or: auto | compare | stats | quit)")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            break
        if q.lower() == "stats":
            show_stats(pacer, stats)
        elif q.lower() == "compare":
            compare = not compare
            print(f"compare mode {'on' if compare else 'off'}")
        elif q.lower() == "auto":
            for item, truth in AUTO:
                handle(item, pacer, warm, stats, compare, truth)
        else:
            handle(q, pacer, warm, stats, compare)
    show_stats(pacer, stats)


if __name__ == "__main__":
    main()
