"""
Pairwise model agreement with Cohen's kappa for ICD-10 predictions.

Why the old matrix showed only 0 or 1:
    It compared the models on ONE case: "same code -> 1, different -> 0".
    Cohen's kappa needs the predictions of two models over MANY cases
    (or many codes), and it corrects the raw agreement for agreement
    expected by chance:

        kappa = (p_o - p_e) / (1 - p_e)

    p_o = observed agreement, p_e = agreement expected by chance.

Two ways of building the paired labels are supported:

    mode="multilabel" (default, matches "the full set of ICD-10 predictions")
        For every case, build a 0/1 vector over the codes any model proposed
        (1 = the model predicted this code). Concatenate the vectors over all
        cases and compute kappa on the two flattened vectors.
        Works even for a SINGLE case, as long as the models together propose
        several codes (each code is one paired observation).

    mode="top1"
        Each model contributes its top-ranked code per case; kappa is computed
        on these categorical labels across cases. Needs several cases.

Codes can be compared at full-code level (I10, E11.9) or category level
(first three characters, e.g. E11.9 -> E11) with level="category".
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, Iterable, List, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

Prediction = Union[str, Sequence[str]]


def _normalise(code: str, level: str) -> str:
    code = str(code).strip().upper().replace(" ", "")
    if level == "category":
        return code.replace(".", "")[:3]
    return code


def _as_set(pred: Prediction, level: str) -> set:
    if pred is None:
        return set()
    if isinstance(pred, str):
        pred = [pred]
    return {_normalise(c, level) for c in pred if str(c).strip()}


def _top1(pred: Prediction, level: str) -> str:
    if pred is None:
        return "NONE"
    if isinstance(pred, str):
        return _normalise(pred, level)
    pred = [c for c in pred if str(c).strip()]
    return _normalise(pred[0], level) if pred else "NONE"


def pairwise_kappa(
    predictions: Dict[str, List[Prediction]],
    mode: str = "multilabel",
    level: str = "full",
) -> pd.DataFrame:
    """
    predictions: {model_name: [prediction_case_1, prediction_case_2, ...]}
        Each prediction is a code string or a list of codes (ranked, best first).
        All models must have the same number of cases, in the same order.
    Returns a symmetric DataFrame of Cohen's kappa values (diagonal = 1.0).
    """
    models = list(predictions)
    n_cases = {len(v) for v in predictions.values()}
    if len(n_cases) != 1:
        raise ValueError(f"All models need the same number of cases, got {n_cases}")
    n = n_cases.pop()

    if mode == "multilabel":
        # one 0/1 vector per model over (case, code) pairs
        vectors = {m: [] for m in models}
        for i in range(n):
            sets = {m: _as_set(predictions[m][i], level) for m in models}
            union = sorted(set().union(*sets.values()))
            for m in models:
                vectors[m].extend(1 if c in sets[m] else 0 for c in union)
        labels = {m: np.array(v) for m, v in vectors.items()}
    elif mode == "top1":
        if n < 2:
            raise ValueError("mode='top1' needs at least 2 cases; use mode='multilabel' for one case")
        labels = {m: np.array([_top1(p, level) for p in predictions[m]]) for m in models}
    else:
        raise ValueError("mode must be 'multilabel' or 'top1'")

    K = pd.DataFrame(np.eye(len(models)), index=models, columns=models)
    for a, b in combinations(models, 2):
        ya, yb = labels[a], labels[b]
        if len(ya) == 0:
            k = np.nan
        elif np.array_equal(ya, yb):
            k = 1.0                      # identical labels: perfect agreement
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                k = cohen_kappa_score(ya, yb)
        K.loc[a, b] = K.loc[b, a] = k
    return K


def plot_agreement_matrix(
    kappa: pd.DataFrame,
    title: str = "Pairwise Model Agreement Matrix",
    ax=None,
    vmin: float = 0.0,
    vmax: float = 1.0,
):
    """Heatmap in the style of thesis Figure 5.8 (RdYlGn, 2 decimals, kappa colour bar)."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6.5))
    else:
        fig = ax.figure
    sns.heatmap(
        kappa.astype(float),
        annot=True, fmt=".2f", cmap="RdYlGn", vmin=vmin, vmax=vmax,
        square=True, linewidths=0.5, linecolor="white",
        cbar_kws={"label": "Cohen's \u03ba Agreement"},
        annot_kws={"fontsize": 11, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Models", fontsize=11)
    ax.set_ylabel("Models", fontsize=11)
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    return fig


def interpret_kappa(k: float) -> str:
    """Landis & Koch (1977) labels, useful for captions and the viva."""
    if np.isnan(k):
        return "undefined"
    if k < 0:
        return "poor (below chance)"
    for upper, name in [(0.20, "slight"), (0.40, "fair"), (0.60, "moderate"), (0.80, "substantial")]:
        if k <= upper:
            return name
    return "almost perfect"


if __name__ == "__main__":
    # Minimal example: 3 cases, each model returns a ranked list of ICD-10 codes
    preds = {
        "Deepseek":    [["I10", "E11.9"], ["J44.9"], ["N18.3", "I10"]],
        "Gemini":      [["I10"], ["J45.909", "J44.9"], ["N18.9"]],
        "O1-Preview":  [["I10", "E11.9"], ["J44.9"], ["N18.3"]],
        "Openbiollm":  [["I11.9"], ["J45.909"], ["N18.9", "E11.9"]],
        "Biomistral":  [["I10", "E11.65"], ["J44.9"], ["N18.3", "I10"]],
    }
    K = pairwise_kappa(preds, mode="multilabel", level="full")
    print(K.round(2))


# ---------------------------------------------------------------------------
# Helpers for this app's result structures
# ---------------------------------------------------------------------------

def extract_model_codes(llm_results: dict, ml_predictions: dict = None, include_ml: bool = True) -> Dict[str, List[str]]:
    """
    Return {model_name: [ranked ICD-10 codes]} for ONE patient, using ALL
    diagnoses each model returned (not only the first one).
    Model names match the thesis figure: Deepseek, Gemini, O1-Preview, Openbiollm, Biomistral.
    """
    codes: Dict[str, List[str]] = {}
    for model_name, result in (llm_results or {}).get("individual_results", {}).items():
        name = model_name.replace("-api", "").title()
        model_codes: List[str] = []
        if result.get("status") == "success":
            for d in (result.get("response") or {}).get("diagnoses", []) or []:
                c = (d.get("icd_code") or "").strip()
                if c and c not in model_codes:
                    model_codes.append(c)
        codes[name] = model_codes
    if include_ml and ml_predictions and ml_predictions.get("predictions"):
        ml_codes: List[str] = []
        for p in ml_predictions["predictions"]:
            c = (p.get("icd_code") or "").strip()
            if c and c not in ml_codes:
                ml_codes.append(c)
        codes["Traditional ML"] = ml_codes
    return codes


def batch_predictions(batch_results: List[dict], include_ml: bool = False) -> Dict[str, List[List[str]]]:
    """
    Collect per-model code lists across all successfully processed patients,
    keeping the same case order for every model (needed for Cohen's kappa).
    """
    per_case = [extract_model_codes(r.get("llm_results", {}), r.get("ml_predictions"), include_ml)
                for r in batch_results if r.get("status") == "success"]
    models: List[str] = []
    for case in per_case:                      # keep first-seen order
        for m in case:
            if m not in models:
                models.append(m)
    return {m: [case.get(m, []) for case in per_case] for m in models}


def figure_to_base64(fig, dpi: int = 100) -> str:
    import base64
    import io
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode()
