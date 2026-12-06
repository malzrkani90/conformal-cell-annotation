#!/usr/bin/env python3
"""Summarise v3_draws.csv: uncertainty per setting and pre-declared verdicts.

Per atlas x representation x k x procedure, over the random draws of calibration donors:
  FDR = mean FDP (FDP = 0 when nothing is accepted), Monte-Carlo SE, two-sided 95% CI,
  one-sided 95% upper bound (mean + 1.645 SE), P(FDP > q), mean throughput and the
  fraction of draws with at least one accepted label.
Verdict (declared before the run):
  zero acceptance    : no cell accepted in any draw
  minimal acceptance : some cells accepted, but mean throughput < 0.5%
  exceeds       : lower 95% bound > q
  within q      : one-sided upper 95% bound <= q
  near q        : otherwise (cannot be distinguished from q in either direction)
The intervals describe variation over random choices of calibration donors within this
cohort; they are not intervals for a population of future cohorts.
"""
import sys, os
import numpy as np, pandas as pd

Q = 0.05
src = sys.argv[1]; outdir = sys.argv[2]
df = pd.read_csv(src)
g = df.groupby(["dataset", "rep", "k", "method"])
s = g.agg(n=("fdp", "size"), FDR=("fdp", "mean"), sd=("fdp", lambda x: x.std(ddof=1)),
          p_over=("fdp", lambda x: (x > Q).mean()), thr=("thr", "mean"),
          any_acc=("n_acc", lambda x: (x > 0).mean())).reset_index()
s["se"] = s.sd / np.sqrt(s.n)
s["lo95"], s["hi95"] = s.FDR - 1.96 * s.se, s.FDR + 1.96 * s.se
s["ub95"] = s.FDR + 1.645 * s.se
# zero acceptance: not one cell accepted in any draw; minimal acceptance: some cells accepted
# in some draws but mean throughput < 0.5% (too few acceptances to judge FDR either way)
s["verdict"] = np.select([s.any_acc == 0, s.thr < 0.005, s.lo95 > Q, s.ub95 <= Q],
                         ["zero acceptance", "minimal acceptance", "exceeds", "within q"], "near q")
NOT_EVAL = ("zero acceptance", "minimal acceptance")
s.round(4).to_csv(os.path.join(outdir, "v3_settings.csv"), index=False)

# overview per procedure and k (evaluable = settings with acceptance)
rows = []
for (k, m), x in s.groupby(["k", "method"]):
    e = x[~x.verdict.isin(NOT_EVAL)]
    rows.append(dict(k=k, method=m, settings=len(x), zero_acceptance=int((x.verdict == "zero acceptance").sum()),
                     minimal_acceptance=int((x.verdict == "minimal acceptance").sum()),
                     within_q=int((e.verdict == "within q").sum()), near_q=int((e.verdict == "near q").sum()),
                     exceeds=int((e.verdict == "exceeds").sum()),
                     mean_FDR=e.FDR.mean(), max_FDR=e.FDR.max(), max_hi95=e.hi95.max(),
                     max_p_over=e.p_over.max(), mean_thr=x.thr.mean()))
ov = pd.DataFrame(rows).round(4)
ov.to_csv(os.path.join(outdir, "v3_overview.csv"), index=False)

# per atlas, mean over representations
at = s.groupby(["dataset", "k", "method"]).agg(FDR_mean=("FDR", "mean"), FDR_max=("FDR", "max"),
                                                hi95_max=("hi95", "max"), thr_mean=("thr", "mean"),
                                                thr_min=("thr", "min"), thr_max=("thr", "max"),
                                                n_exceeds=("verdict", lambda v: int((v == "exceeds").sum())),
                                                n_near=("verdict", lambda v: int((v == "near q").sum())),
                                                n_zero=("verdict", lambda v: int((v == "zero acceptance").sum())),
                                                n_minimal=("verdict", lambda v: int((v == "minimal acceptance").sum()))).reset_index().round(4)
at.to_csv(os.path.join(outdir, "v3_atlas.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(ov.to_string())
print(at.to_string())
