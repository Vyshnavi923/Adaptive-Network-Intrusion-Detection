import pandas as pd
from scipy.stats import ks_2samp
from .data_loader import FEATURES
from .preprocessing import NUMERIC

def compare_numeric_distributions(reference_df, new_df, p_threshold=0.05):
    """Run two-sample KS tests on numeric NSL-KDD input features."""
    rows = []
    for feature in NUMERIC:
        ref = pd.to_numeric(reference_df[feature], errors="coerce").dropna()
        new = pd.to_numeric(new_df[feature], errors="coerce").dropna()
        if len(ref) == 0 or len(new) == 0:
            continue
        stat, p_value = ks_2samp(ref, new, alternative="two-sided", method="auto")
        rows.append({
            "feature": feature,
            "ks_statistic": float(stat),
            "p_value": float(p_value),
            "potential_drift": bool(p_value < p_threshold)
        })
    report = pd.DataFrame(rows)
    # Simple family-level flag: any feature is significant. This is exploratory;
    # multiple-testing correction and practical effect thresholds should be considered.
    drift = bool(report["potential_drift"].any()) if not report.empty else False
    return report, drift
