"""Simulate a batch of production traffic where two features have shifted."""
import numpy as np

from drift import any_major, drift_report

rng = np.random.default_rng(42)
n_ref, n_cur = 5000, 2000

reference = {
    "age": rng.normal(38, 11, n_ref),
    "order_value": rng.lognormal(3.6, 0.6, n_ref),
    "sessions_7d": rng.poisson(4.0, n_ref),
    "device": rng.choice(["ios", "android", "web"], n_ref, p=[0.45, 0.35, 0.20]),
    "plan": rng.choice(["free", "pro", "team"], n_ref, p=[0.70, 0.22, 0.08]),
}
current = {
    "age": rng.normal(38.5, 11.2, n_cur),                                # unchanged
    "order_value": rng.lognormal(3.9, 0.75, n_cur),                      # shifted up + wider
    "sessions_7d": rng.poisson(4.1, n_cur),                              # unchanged
    "device": rng.choice(["ios", "android", "web"], n_cur, p=[0.30, 0.55, 0.15]),  # android surge
    "plan": rng.choice(["free", "pro", "team"], n_cur, p=[0.68, 0.23, 0.09]),      # unchanged
}

report = drift_report(reference, current)

print(f"{'feature':<14}{'kind':<13}{'PSI':>8}{'p_value':>11}{'KS/chi2':>10}  verdict")
for d in report:
    p = "n/a" if d.p_value is None else f"{d.p_value:.2e}"
    stat = "n/a" if d.statistic is None else f"{d.statistic:.3f}"
    print(f"{d.feature:<14}{d.kind:<13}{d.psi:>8.4f}{p:>11}{stat:>10}  {d.verdict}")

print()
print("needs investigation:", [d.feature for d in report if d.verdict != "stable"])
print("any major drift:", any_major(report))
