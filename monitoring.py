"""Population Stability Index for batch feature monitoring."""
import numpy as np
import pandas as pd
from engine import FEATURES, synthetic

def drift_report(current, reference=None):
    reference = synthetic(5000, seed=42) if reference is None else reference
    rows = []
    for feature in FEATURES:
        base = reference[feature].to_numpy(dtype=float)
        now = current[feature].to_numpy(dtype=float)
        if len(now) == 0 or not np.isfinite(now).all():
            raise ValueError("Drift monitoring requires nonempty finite data")
        edges = np.unique(np.quantile(base, np.linspace(0, 1, 11))[1:-1])
        bins = np.r_[-np.inf, edges, np.inf]
        a = np.histogram(base, bins=bins)[0] + 0.5
        b = np.histogram(now, bins=bins)[0] + 0.5
        p, q = a/a.sum(), b/b.sum()
        psi = float(np.sum((q-p)*np.log(q/p)))
        rows.append({"feature":feature,"psi":psi,"status":"shift" if psi>=.25 else "watch" if psi>=.1 else "stable"})
    return pd.DataFrame(rows)
