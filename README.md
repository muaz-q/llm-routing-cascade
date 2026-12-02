# Budget-paced LLM cascades under task shift

![Dashboard](docs/screenshots/tab1.png)

**Documents:** [IEEE paper](docs/Team25_IEEE_Paper_LLM_Routing.pdf) · [Project report](docs/Team25_Project_Report_LLM_Routing.pdf) · [Slides](docs/Team25_LLM_Routing_PPT.pptx)

| Live cascade (real local models) | Shift replay (FIXED vs PACED) |
|---|---|
| ![Live cascade](docs/screenshots/tab2.png) | ![Shift replay](docs/screenshots/tab3.png) |

Mini project (Team 25), UE24AM343AB5 Prompt Engineering and Optimization for Generative AI, PES University: *Cost-aware LLM routing with confidence-based escalation*.

Team: Muaz Iqubal (PES2UG24AM091), Zaid Mallik (PES2UG24AM093), Masti Choraria (PES2UG24AM087).

**Quick demo:** `pip install -r requirements.txt`, `python get_data.py`, then `python app.py` and open http://localhost:8000.

## The question

A cascade sends each question to a cheap model first. It escalates to an expensive model only when it doesn't trust the cheap answer.

FrugalGPT, AutoMix and the 2026 calibration papers (UCCI) all decide *offline* how much to escalate. They learn a confidence threshold once, from labelled data.

**What happens when the questions a deployed system receives change type, and you have a hard spending limit?**

## What is already published (checked 2026-10-19)

| Idea | Already done by |
|---|---|
| Cheap-then-expensive cascade under an average budget | FrugalGPT (TMLR 2024) |
| Calibrated confidence for escalation | UCCI (arXiv 2605.18796, 2026): one workload, no shift |
| Whole-workload budget for **one-shot routing** | WISERouter (2607.23765), Drift-Aware Routing (2609.00662), ParetoBandit (2604.00136): bandit routers that need reward feedback |
| Learning a cascade online from the big model's answers | Online Cascade Learning (2402.04513): no hard budget, no correction for which answers it gets to see |
| Escalating only where the big model rescues the answer | Signed Rescue Routing (2609.07786): fixed escalation budget, trained offline |

Calibrated escalation and a hard running budget are each covered separately by at least one 2026 paper.

What we did **not** find is a study of a **cascade** under a **hard total budget** when the **mix of tasks shifts to an unseen type**, with **no human labels at run time**. That is what this project measures.

## Setup

- **Data:** RouterBench (0-shot), which holds saved answers, correctness scores and real API costs. Nothing is called live, so experiments are free and repeatable.
- **Cascade:**
  - Mixtral-8x7B answers every question.
  - Mistral-7B also answers, only so we can check whether the two agree.
  - GPT-4 is called on escalation.
- **Domains:** MMLU, HellaSwag, GSM8K, ARC-Challenge, Winogrande and MBPP. That is 34,698 questions.
- **Confidence scorer:** logistic regression on the prompt, the cheap answer and the agreement signal. It is trained on labelled *source* data, as FrugalGPT does.
- **Budget:** every cheap call is paid for, plus X% of what escalating everything would cost (X = 10, 20 or 30%).
- **Shift experiment:**
  - Train on five domains.
  - Stream 2,000 questions from those five, then 2,000 from the sixth (unseen) domain.
  - Repeat with each domain held out and with 5 random seeds, for 810 runs in total.

### Policies compared

| Policy | What it does |
|---|---|
| cheap only | never escalates |
| fixed threshold (offline) | FrugalGPT/UCCI-style: one threshold set on validation data to meet the budget on average |
| random (paced) | escalates at random, at whatever rate the money left allows |
| **paced** | escalates the top-q of recent scores; q is re-solved after every question from money left ÷ questions left |
| paced + online | as above, but keeps retraining the scorer from GPT-4's answers (no human labels); variants with and without a random 5% audit plus inverse-propensity weights |
| oracle | knows every answer; an upper bound |

Every policy shares one safety check: it never escalates if doing so could leave too little money to pay for the cheap model on the remaining questions.

## Results (5 seeds, mean)

### 1. Fixed thresholds stop spending when the questions change, and lose accuracy

Accuracy on the unseen domain, with a 20% budget:

| Unseen domain | cheap only | fixed threshold | **paced** | random (paced) | oracle |
|---|---|---|---|---|---|
| ARC-Challenge | 0.832 | 0.835 | **0.894** | 0.891 | 0.971 |
| GSM8K | 0.456 | 0.457 | **0.471** | 0.483 | 0.657 |
| HellaSwag | 0.413 | 0.461 | **0.529** | 0.528 | 0.853 |
| MMLU | 0.638 | 0.676 | **0.709** | 0.709 | 0.853 |
| Winogrande | 0.552 | 0.552 | **0.678** | 0.684 | 0.909 |

The offline threshold uses only **33% (GSM8K) to 92% (MMLU)** of the money it was given. On ARC and Winogrande it escalates **under 1%** of the new questions. This is because the scorer's confidence moves when the questions change, and a fixed threshold can't notice. Pacing uses the budget and gains between **+1 point (GSM8K) and +13 points (Winogrande)** on the new domain.

### 2. The confidence signal does not carry over to new kinds of questions

| | AUROC on source domains | AUROC on the unseen domain |
|---|---|---|
| ARC | 0.70 | 0.54 |
| GSM8K | 0.73 | **0.38** (worse than a coin flip) |
| HellaSwag | 0.72 | 0.48 |
| MMLU | 0.66 | 0.62 |
| Winogrande | 0.71 | 0.51 |

AUROC is the chance that the scorer ranks a wrong answer above a right one, so 0.5 is a coin flip. On a new domain the scorer is roughly a coin flip, which is why "paced" ties "random (paced)" in table 1. Its gain comes from **spending the money**, not from **picking better questions**.

The agreement signal flips meaning across tasks:
- On GSM8K, the two cheap models agreeing means the answer is right 64% of the time, against 37% when they disagree.
- On HellaSwag, agreeing means it is *less* likely to be right (35% against 61%), because both models lean towards picking option "A".

### 3. Under a hard budget, calibration error (ECE) is the wrong thing to measure

We kept the scorer's ranking fixed and only distorted its calibration (p → p^k):

| distortion | ECE | AUROC | fixed threshold accuracy | paced accuracy |
|---|---|---|---|---|
| none | 0.023 | 0.714 | 0.628 | 0.628 |
| k = 0.5 | 0.212 | 0.714 | 0.594 | 0.629 |
| k = 2 | 0.210 | 0.714 | 0.571 (spends 33%) | 0.628 |
| k = 3 | 0.311 | 0.714 | 0.568 (spends 31%) | 0.628 |

A paced cascade depends only on the **ranking** of confidence, so its result does not change. Papers that report ECE gains (UCCI: 0.12 → 0.03) are measuring something a budgeted cascade doesn't need.

### 4. Negative result: learning online from GPT-4's answers did not help

Retraining the scorer from GPT-4's answers during the stream did not reliably beat the frozen scorer, with or without the audit and inverse-propensity correction. Even the same learner given **true human labels** did not beat it within 2,000 questions (table 1 in `results/summary.txt`).

So the bottleneck is the **features**, not the labels: nothing in "prompt text + cheap answer + do two cheap models agree" predicts errors on a new task type. The gap to the oracle (for example HellaSwag 0.53 against 0.85) is what a better signal could win.

### Budget guarantee

1 of 810 runs overspent, by 0.04% (GSM8K, which has much longer prompts than the source data). In the replay the system only *estimates* the price of future calls.

A real deployment caps each answer's length (`max_tokens`), which gives every call a known maximum price. With that cap the safety check is exact.

## What is new here (claimable)

1. A **budget-paced cascade** that keeps a hard total budget on a live stream with no labels, and does not under-spend when the task mix shifts. The offline thresholds used by FrugalGPT-style and calibration-based cascades waste up to 67% of the budget under shift.
2. **Evidence that cheap-model confidence does not transfer** across task types: AUROC falls to 0.38 to 0.62, and the agreement signal reverses sign.
3. **Under a hard budget, ranking (AUROC) matters and calibration (ECE) does not**, shown by changing calibration while keeping ranking fixed.

## Future work

The paced framework is done. The open problem is a **confidence signal that transfers to new task types**. Candidates:
- **Token probabilities** from a local model we run ourselves. Ollama with llama3.2 is already on this machine; RouterBench has no log-probabilities.
- **Self-consistency:** sample the cheap model a few times and measure how often it agrees with itself.
- **Signed rescue:** predict whether GPT-4 would *fix* the answer, not just whether the cheap answer is wrong.

## Limitations

- GSM8K in RouterBench is graded by an LLM judge on a 0 to 1 scale. We count 0.75 or above as correct, so those labels are noisy.
- MBPP (code) has no cheap way to compare two answers, so it gets no agreement signal and no pseudo-labels.
- Costs are 2023-24 API prices from RouterBench.
- Online learners refit a logistic regression every 100 labels. A stronger learner might do better.

## How to run

```
pip install -r requirements.txt
python get_data.py            # downloads RouterBench (~100 MB), loads it with a pandas/numpy-only loader
python run_experiments.py     # all experiments, 5 seeds (about 1 hour on 4 cores); --quick for 1 seed
python summarize.py           # the tables above
python -m pytest tests        # 74 tests: answer parsing, hard budget, IPW weights, oracle bound, live engine
python run_experiments.py --fast   # ~80 s: headline shift results for all 5 task types (writes results_fast/)
python summarize.py results_fast
python demo.py                # live demo (~30 s): FIXED vs PACED on one stream, before and after the shift
python demo.py --unseen winogrande --budget 0.3
```

### The demo dashboard

```
python app.py                 # or double-click "Start Demo.bat"; opens http://localhost:8000
```

The page has four tabs and needs no internet:
1. **The idea:** the cascade in one picture, the old way vs ours, and the headline numbers.
2. **Live cascade:** type a question. Real local models answer it, and the page shows each step:
   - the cheap answer;
   - its tokens coloured by probability;
   - the pacing rule;
   - the strong model's answer, if it escalated;
   - the hard-budget bar, with what a fixed threshold would have spent.
3. **Shift replay:** 1,000 real RouterBench questions, where the task type changes halfway. It animates the budget-spending curves of FIXED and PACED.
4. **Findings:** the result charts. This includes the "next step" experiment, once `signals_experiment.py` has run.

### Live demo with real models (type your own questions)

```
ollama pull qwen2.5:0.5b      # cheap model; llama3.2 (3B) is the strong one
python live_demo.py           # type questions; commands: auto | compare | stats | quit
python live_demo.py --auto    # 10 built-in questions with known answers, marked right/wrong
```

This runs the same paced rule on real local models, one question at a time:
- **Cheap model:** qwen2.5 0.5B.
- **Strong model:** llama3.2 3B.
- **Confidence:** the cheap model's own token probabilities. This is the "next step" signal from above; RouterBench doesn't store these.
- **Prices:** illustrative and proportional to model size (0.5 vs 3 credits per token).
- **Exact budget check:** every answer has a length cap.

The first run asks 20 practice questions to set up the pacing window, then caches the result in `data/live_seed.json`.

The figures are in `results/`. `shift_budget_and_accuracy.png` shows results 1 and 2 in one picture.

## Files

| Path | What it is |
|---|---|
| `src/rbcascade/data.py` | loads RouterBench safely and builds one row per question (correctness, cost, extracted answers, agreement) |
| `src/rbcascade/scorer.py` | offline confidence scorer, ECE and AUROC |
| `src/rbcascade/simulate.py` | the stream replay, the hard-budget check, every policy and the oracle |
| `run_experiments.py` | experiments 1 to 3, CSVs and figures |
| `summarize.py` | prints the result tables |
| `demo.py` | the readable replay demo (RouterBench, FIXED vs PACED under shift) |
| `live_demo.py`, `src/rbcascade/live.py` | the live cascade on real local models (Ollama), with typed questions |
| `tests/test_core.py` | unit tests |
