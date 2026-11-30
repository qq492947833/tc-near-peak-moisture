"""Event averages within SID and equal-SID bootstrap of actual rise integrals."""
import numpy as np

SEED = 650117
B = 2000


def summarize_units(units, replicates=B, seed=SEED):
    good = units[np.isfinite(units.value)]
    sid_values = good.groupby('sid').value.mean().sort_index()
    a = sid_values.to_numpy(float)
    n = len(a)
    estimate = float(a.mean()) if n else np.nan
    if n < 2:
        return {'estimate': estimate, 'ci_lower': np.nan, 'ci_upper': np.nan, 'p': np.nan,
                'n_sid': n, 'n_events': len(good), 'n_attempted': replicates,
                'n_estimable': 0, 'n_failed': replicates, 'status': 'INSUFFICIENT_SID_SUPPORT'}, np.full(replicates, np.nan), sid_values
    index = np.random.default_rng(seed).integers(0, n, size=(replicates, n))
    draws = a[index].mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    p = (1 + np.count_nonzero(np.abs(draws - estimate) >= abs(estimate))) / (replicates + 1)
    return {'estimate': estimate, 'ci_lower': float(lo), 'ci_upper': float(hi), 'p': float(p),
            'n_sid': n, 'n_events': len(good), 'n_attempted': replicates,
            'n_estimable': replicates, 'n_failed': 0, 'status': 'ESTIMATED'}, draws, sid_values
