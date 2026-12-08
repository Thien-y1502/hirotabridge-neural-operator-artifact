from __future__ import annotations

import numpy as np
import pandas as pd

from hirotabridge.evaluation import fit_reliability_model, reliability_summary


def test_reliability_excludes_and_reports_nonfinite_rows() -> None:
    validation = pd.DataFrame(
        {
            "pde_residual_score": [0.1, 0.2, 0.3, 0.4, np.nan],
            "composition_score": [0.01, 0.03, 0.02, 0.08, 0.1],
            "mass_balance_error": [0.001, 0.004, 0.002, 0.009, 0.01],
            "relative_l2": [0.02, 0.05, 0.04, 0.1, np.nan],
        }
    )
    weights = fit_reliability_model(validation)
    summary = reliability_summary(validation, weights)
    assert np.isfinite(weights).all()
    assert summary["n_valid"] == 4
    assert summary["n_total"] == 5
    assert np.isfinite(summary["spearman_error_risk"])
