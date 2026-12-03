"""Paired comparisons of planners over the instances of the main experiment.

Relative differences are ratios of totals over instances, 100 (sum X / sum Y - 1),
not means of per-instance ratios. Shares of late or unserved customers are means
of per-instance shares.

Dependence: the instance with index k has the same customers on all three days,
and the generator seed 100 + k, shared by the three sizes, also fixes the cluster
centres of the district. The 45 instances therefore form 5 blocks of nine (three
sizes on three days). Confidence intervals resample these blocks with replacement
(block bootstrap, percentile interval, ``design.BOOTSTRAP_REPLICATES``
replicates, seed ``design.BOOTSTRAP_SEED``).

Wilcoxon signed-rank test: ``scipy.stats.wilcoxon`` on the paired differences,
two-sided, ``zero_method="wilcox"`` (zero differences dropped), no continuity
correction, ``method="auto"`` (exact distribution without ties or zeros and at
most 50 pairs, otherwise the normal approximation with tie correction). The
45 pairs are not independent (see above), so the p-values are descriptive.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon

from . import design


def pooled_pct(x, y) -> float | None:
    """100 (sum x / sum y - 1); None if sum y = 0 (e.g. floors of P3)."""
    if float(np.sum(y)) == 0.0:
        return None
    return 100.0 * (float(np.sum(x)) / float(np.sum(y)) - 1.0)


def block_bootstrap_pct(x, y, blocks, replicates=design.BOOTSTRAP_REPLICATES) -> list[float]:
    """95% percentile interval of ``pooled_pct(x, y)`` resampling whole blocks."""
    x, y, blocks = np.asarray(x, float), np.asarray(y, float), np.asarray(blocks)
    labels = sorted(set(blocks.tolist()))
    sx = np.array([x[blocks == b].sum() for b in labels])
    sy = np.array([y[blocks == b].sum() for b in labels])
    rng = np.random.default_rng(design.BOOTSTRAP_SEED)
    drawn = rng.integers(len(labels), size=(replicates, len(labels)))
    values = 100.0 * (sx[drawn].sum(axis=1) / sy[drawn].sum(axis=1) - 1.0)
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def wilcoxon_test(x, y) -> dict:
    """Two-sided signed-rank test of x - y; ``n`` counts the nonzero differences."""
    d = np.asarray(x, float) - np.asarray(y, float)
    nonzero = int(np.count_nonzero(d))
    result = wilcoxon(d, zero_method="wilcox", correction=False, method="auto")
    return {
        "n_pairs": len(d),
        "n_nonzero": nonzero,
        "ties": len(d) - nonzero,
        "statistic": float(result.statistic),
        "p": float(result.pvalue),
    }
