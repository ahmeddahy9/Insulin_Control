"""Paired statistics: Wilcoxon signed-rank, paired bootstrap CI, effect sizes."""
from __future__ import annotations
import numpy as np
from scipy.stats import wilcoxon


def paired_summary(a, b, n_boot: int = 20_000, seed: int = 0) -> dict:
    """Summarise a - b for paired samples (median diff, bootstrap 95 % interval,
    Wilcoxon p, matched-pairs rank-biserial correlation)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = np.median(d[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    nz = d[d != 0]
    if len(nz) == 0:
        p, rbc = 1.0, 0.0
    else:
        p = float(wilcoxon(nz).pvalue)
        ranks = np.argsort(np.argsort(np.abs(nz))) + 1
        rbc = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())
    return dict(n=len(d), median_diff=float(np.median(d)), ci_lo=float(lo), ci_hi=float(hi),
                wilcoxon_p=p, rank_biserial=rbc, frac_a_lower=float(np.mean(d < 0)))
