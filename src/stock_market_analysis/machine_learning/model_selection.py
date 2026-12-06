"""Small deterministic helpers for validation-only model selection."""

import pandas as pd


def select_best_candidate(metrics: pd.DataFrame, family: str) -> str:
    """Choose a candidate by pooled validation AUC, then balanced accuracy."""
    required = {"family", "candidate_id", "scope", "roc_auc", "balanced_accuracy"}
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(
            "Validation metrics are missing columns: "
            + ", ".join(sorted(missing))
        )

    pooled = metrics.loc[
        (metrics["family"] == family) & (metrics["scope"] == "pooled")
    ].copy()
    if pooled.empty:
        raise ValueError(f"No pooled validation metrics found for {family}.")
    pooled["roc_auc"] = pd.to_numeric(pooled["roc_auc"], errors="coerce")
    pooled["balanced_accuracy"] = pd.to_numeric(
        pooled["balanced_accuracy"], errors="coerce"
    )
    if pooled[["roc_auc", "balanced_accuracy"]].isna().any().any():
        raise ValueError(f"Validation metrics for {family} contain missing scores.")
    pooled = pooled.sort_values(
        ["roc_auc", "balanced_accuracy", "candidate_id"],
        ascending=[False, False, True],
        kind="stable",
    )
    return str(pooled.iloc[0]["candidate_id"])
