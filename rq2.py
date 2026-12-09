""" RQ2: whether identifying the pun word is associated with explanation quality.

Input:
    data/cmpt_491_pun_collection_final.xlsx 

Outputs:
    data/rq2_summary.csv
    data/rq2_tests.csv
    data/rq2_figures/pun_word_identification_trends.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cmpt_491_pun_collection_final.xlsx"
OUTPUT_DIR = BASE_DIR / "data"
FIGURES_DIR = OUTPUT_DIR / "rq2_figures"


MODEL_COLUMNS = {
    "Gemini": {
        "word": "Gemini Pun Word Identification (0–2)",
        "semantic": "Gemini Semantic Interpretation & Context (0–2)",
        "completeness": "Gemini Explanation Completeness (0–2)",
    },
    "ChatGPT": {
        "word": "GPT Pun Word Identification (0–2)",
        "semantic": "GPT Semantic Interpretation & Context (0–2)",
        "completeness": "GPT Explanation Completeness (0–2)",
    },
}


def validate_scores(data: pd.DataFrame, column: str, allowed: set[int]) -> pd.Series:
    """Return a numeric score column after validating every value."""
    scores = pd.to_numeric(data[column], errors="coerce")
    invalid = ~scores.isin(allowed)
    if invalid.any():
        examples = data.loc[invalid, ["Joke ID", column]].head().to_dict("records")
        raise ValueError(f"Invalid values in {column}: {examples}")
    return scores.astype(int)


OUTCOMES = {
    "Semantic interpretation & context (0-2)": "Semantic Interpretation & Context",
    "Explanation completeness (0-2)": "Explanation Completeness",
    "Combined explanation quality (0-4)": "Combined Explanation Quality",
}


def summarize_groups(data: pd.DataFrame, model: str) -> list[dict]:
    """Summarize each explanation dimension by word-identification group."""
    rows = []
    for group, subset in data.groupby("Correct Pun Word", sort=False):
        for outcome, column in OUTCOMES.items():
            scores = subset[column]
            rows.append(
                {
                    "Model": model,
                    "Outcome": outcome,
                    "Group": "Correctly identified" if group else "Not correctly identified",
                    "Pun-word identification scores included": "2" if group else "0 or 1",
                    "Valid responses": len(subset),
                    "Mean score": scores.mean(),
                    "Median score": scores.median(),
                    "SD score": scores.std(ddof=1),
                }
            )
    return rows


def test_association(data: pd.DataFrame, model: str, outcome: str, column: str) -> dict:
    """Compare one explanation dimension between the two RQ2 groups."""
    correct = data.loc[data["Correct Pun Word"], column]
    not_correct = data.loc[~data["Correct Pun Word"], column]

    if correct.empty or not_correct.empty:
        raise ValueError(f"{model}: both comparison groups must be non-empty.")

    # The two-sided test makes no directional claim beyond the stated association.
    statistic, mann_whitney_p = mannwhitneyu(
        correct, not_correct, alternative="two-sided", method="asymptotic"
    )
    rank_biserial = (2 * statistic / (len(correct) * len(not_correct))) - 1

    return {
        "Model": model,
        "Outcome": outcome,
        "Valid responses": len(data),
        "Correct word identification (n)": len(correct),
        "Not-correct word identification (n)": len(not_correct),
        "Correct group mean score": correct.mean(),
        "Not-correct group mean score": not_correct.mean(),
        "Mann-Whitney U": statistic,
        "Mann-Whitney p-value": mann_whitney_p,
        "Rank-biserial correlation": rank_biserial,
    }


def add_holm_adjustments(tests: pd.DataFrame) -> pd.DataFrame:
    """Apply Holm correction across the six primary RQ2 tests."""
    tests = tests.copy()
    tests["Mann-Whitney Holm p-value"] = np.nan
    tests["Mann-Whitney Holm p-value"] = multipletests(
        tests["Mann-Whitney p-value"], method="holm"
    )[1]
    return tests


def plot_results(model_data: dict[str, pd.DataFrame]) -> None:
    """Save the main clustered-bar RQ2 comparison."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    component_colors = {
        "Semantic Interpretation & Context": "#3268B2",
        "Explanation Completeness": "#E07A35",
    }
    component_labels = {
        "Semantic Interpretation & Context": "Semantic interpretation & context",
        "Explanation Completeness": "Explanation completeness",
    }
    x_values = np.array([0, 1])

    bar_width = 0.32

    for axis, (model, data) in zip(axes, model_data.items()):
        counts = data["Correct Pun Word"].value_counts().reindex([False, True], fill_value=0)
        semantic_means = (
            data.groupby("Correct Pun Word")["Semantic Interpretation & Context"]
            .mean()
            .reindex([False, True])
        )
        completeness_means = (
            data.groupby("Correct Pun Word")["Explanation Completeness"]
            .mean()
            .reindex([False, True])
        )
        semantic_bars = axis.bar(
            x_values - bar_width / 2,
            semantic_means,
            width=bar_width,
            color=component_colors["Semantic Interpretation & Context"],
            label=component_labels["Semantic Interpretation & Context"],
        )
        completeness_bars = axis.bar(
            x_values + bar_width / 2,
            completeness_means,
            width=bar_width,
            color=component_colors["Explanation Completeness"],
            label=component_labels["Explanation Completeness"],
        )
        axis.bar_label(semantic_bars, fmt="%.2f", padding=3, fontsize=10)
        axis.bar_label(completeness_bars, fmt="%.2f", padding=3, fontsize=10)

        for position, count in enumerate(counts):
            axis.text(
                position, -0.15, f"n = {count}", ha="center", color="#555555", fontsize=10
            )

        axis.set_title(model, fontweight="bold", fontsize=14)
        axis.set_xticks(x_values)
        axis.set_xticklabels(["Not fully\ncorrect", "Fully\ncorrect"], fontsize=11)
        axis.set_xlim(-0.55, 1.55)
        axis.set_ylim(-0.28, 2.15)
        axis.set_yticks(range(3))
        axis.tick_params(axis="y", labelsize=11)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Average rubric score (0-2)", fontsize=12)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
        fontsize=11,
    )
    fig.suptitle(
        "Explanation Scores by Pun-Word Identification Accuracy",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.13, 1, 0.90])
    fig.savefig(FIGURES_DIR / "pun_word_identification_trends.png", dpi=300)
    plt.close(fig)


def main() -> None:
    data = pd.read_excel(DATA_PATH, sheet_name="Dataset")
    if data["Joke ID"].isna().any() or not data["Joke ID"].is_unique:
        raise ValueError("Dataset must contain one unique, non-missing Joke ID per row.")

    summary_rows: list[dict] = []
    test_rows: list[dict] = []
    prepared: dict[str, pd.DataFrame] = {}

    for model, columns in MODEL_COLUMNS.items():
        needed = ["Joke ID", *columns.values()]
        missing = set(needed) - set(data.columns)
        if missing:
            raise KeyError(f"Dataset is missing columns for {model}: {sorted(missing)}")

        model_data = data[["Joke ID", *columns.values()]].copy()
        model_data["Pun Word Identification"] = validate_scores(
            model_data, columns["word"], {0, 1, 2}
        )
        semantic = validate_scores(model_data, columns["semantic"], {0, 1, 2})
        completeness = validate_scores(model_data, columns["completeness"], {0, 1, 2})
        model_data["Semantic Interpretation & Context"] = semantic
        model_data["Explanation Completeness"] = completeness
        model_data["Combined Explanation Quality"] = semantic + completeness
        model_data["Correct Pun Word"] = model_data["Pun Word Identification"].eq(2)
        prepared[model] = model_data

        summary_rows.extend(summarize_groups(model_data, model))
        for outcome, column in OUTCOMES.items():
            test_rows.append(test_association(model_data, model, outcome, column))

    summary = pd.DataFrame(summary_rows)
    tests = add_holm_adjustments(pd.DataFrame(test_rows))

    summary.to_csv(OUTPUT_DIR / "rq2_summary.csv", index=False)
    tests.to_csv(OUTPUT_DIR / "rq2_tests.csv", index=False)
    plot_results(prepared)

    print("RQ2 analysis complete.")
    print(f"Saved: {OUTPUT_DIR / 'rq2_summary.csv'}")
    print(f"Saved: {OUTPUT_DIR / 'rq2_tests.csv'}")
    print(f"Saved: {FIGURES_DIR / 'pun_word_identification_trends.png'}")


if __name__ == "__main__":
    main()
