"""Print the headline tables from results/*.csv.

    python summarize.py                 # the full 5-seed results
    python summarize.py results_fast    # the output of run_experiments.py --fast
"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent / (sys.argv[1] if len(sys.argv) > 1 else "results")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)

ind = pd.read_csv(OUT / "in_distribution.csv")
shift = pd.read_csv(OUT / "shift.csv")

print("== In-distribution: accuracy (mean over seeds) ==")
print(ind.pivot_table(index="policy", columns="budget_frac", values="accuracy").round(3))
print("\n== In-distribution: spend / budget ==")
print(ind.pivot_table(index="policy", columns="budget_frac", values="spend_over_budget").round(2))

print("\n== Shift: accuracy on the unseen domain, budget 20% ==")
s = shift[shift.budget_frac == 0.2]
print(s.pivot_table(index="policy", columns="unseen_domain", values="acc_shifted").round(3))
print("\n== Shift: accuracy over the whole stream, averaged over domains ==")
print(shift.pivot_table(index="policy", columns="budget_frac", values="accuracy").round(3))
print("\n== Shift: spend / budget (fixed threshold vs paced), budget 20% ==")
print(s.pivot_table(index="policy", columns="unseen_domain", values="spend_over_budget").round(2))
print("\n== Shift: escalation rate after the shift, budget 20% ==")
print(s.pivot_table(index="policy", columns="unseen_domain", values="esc_rate_shifted").round(3))
print("\nany budget violations:", int(shift.violated.sum() + ind.violated.sum()))

print("\n== Calibration of the offline scorer ==")
print(pd.read_csv(OUT / "calibration_in_distribution.csv").mean(numeric_only=True).round(3).to_string())
print(pd.read_csv(OUT / "calibration_shift.csv").groupby("setting").mean(numeric_only=True).drop(columns="seed").round(3))

print("\n== Calibration vs ranking (same ranking, distorted calibration) ==")
print(pd.read_csv(OUT / "calibration_vs_ranking.csv")[["distortion_k", "ece", "auroc", "policy", "accuracy", "spend_over_budget", "escalation_rate"]].round(3))
