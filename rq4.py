
import json
from pathlib import Path

import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


# ============================================================
# 1. File paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

evaluation_path = DATA_DIR / "cmpt_491_pun_collection_final.xlsx"
human_path = DATA_DIR / "combined_puns.json"

models = ["Gemini", "GPT"]
metrics = ["Accuracy", "Completeness", "Quality"]

ALPHA = 0.05


# ============================================================
# 2. Load LLM evaluation data
# ============================================================

evaluations = pd.read_excel(
    evaluation_path,
    sheet_name="Dataset"
)


# ============================================================
# 3. Load original human annotations
# ============================================================

with open(human_path, encoding="utf-8") as f:
    original_data = json.load(f)

print("Evaluation rows:", len(evaluations))
print("Original dataset records:", len(original_data))


# ============================================================
# 4. Prepare human annotation data
# ============================================================

human_data = pd.DataFrame(original_data)

human_data = human_data[
    ["id", "Funniness (1-5)", "Is a Joke?"]
]

human_data = human_data.rename(
    columns={"id": "Joke ID"}
)


# ============================================================
# 5. Merge datasets using Joke ID
# ============================================================

data = evaluations.merge(
    human_data,
    on="Joke ID",
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\nMerged dataset rows:", len(data))

print("\nMatching results:")
print(data["_merge"].value_counts())

if not data["_merge"].eq("both").all():
    raise ValueError("Some jokes could not be matched.")

data = data.drop(columns=["_merge"])


# ============================================================
# 6. Filter valid human funniness ratings
# ============================================================

# The specified funniness scale is 1-5.
# Exclude zero entries and other values outside this scale.
# Mean funniness is conditional on valid recorded ratings.

data["Valid Ratings"] = data["Funniness (1-5)"].apply(
    lambda ratings: [
        r for r in ratings
        if isinstance(r, (int, float))
        and not isinstance(r, bool)
        and 1 <= r <= 5
    ] if isinstance(ratings, list) else []
)


# ============================================================
# 7. Calculate mean human funniness
# ============================================================

data["Mean Funniness"] = data["Valid Ratings"].apply(
    lambda ratings: np.mean(ratings)
    if len(ratings) > 0 else np.nan
)


# ============================================================
# 8. Calculate sample rating variance
# ============================================================

# Sample variance uses n - 1.
# At least two valid ratings are required.

data["Rating Variance"] = data["Valid Ratings"].apply(
    lambda ratings: np.var(ratings, ddof=1)
    if len(ratings) > 1 else np.nan
)


# ============================================================
# 9. Count valid human ratings
# ============================================================

data["Rating Count"] = data["Valid Ratings"].apply(len)


# ============================================================
# 10. Display human funniness results
# ============================================================

print("\nHuman funniness statistics:")

print(data[[
    "Joke ID",
    "Funniness (1-5)",
    "Valid Ratings",
    "Mean Funniness",
    "Rating Variance",
    "Rating Count"
]].head(10).to_string(index=False))

print("\nOverall descriptive statistics:")

print(data[[
    "Mean Funniness",
    "Rating Variance",
    "Rating Count"
]].describe())

print("\nTotal valid human ratings:")
print(data["Rating Count"].sum())

print("\nJokes without valid funniness ratings:")
print(data["Mean Funniness"].isna().sum())

print("\nJokes without calculable rating variance:")
print(data["Rating Variance"].isna().sum())


# ============================================================
# 11. Define LLM evaluation columns
# ============================================================

score_columns = {
    "Gemini Detection": (
        "Gemini Detection Correct (0/1)",
        [0, 1]
    ),
    "Gemini Accuracy": (
        "Gemini Semantic Interpretation & Context (0–2)",
        [0, 1, 2]
    ),
    "Gemini Completeness": (
        "Gemini Explanation Completeness (0–2)",
        [0, 1, 2]
    ),
    "GPT Detection": (
        "GPT Detection Correct (0/1)",
        [0, 1]
    ),
    "GPT Accuracy": (
        "GPT Semantic Interpretation & Context (0–2)",
        [0, 1, 2]
    ),
    "GPT Completeness": (
        "GPT Explanation Completeness (0–2)",
        [0, 1, 2]
    )
}


# ============================================================
# 12. Validate evaluation scores
# ============================================================

print("\nValidating LLM evaluation scores:")

for name, (column, allowed) in score_columns.items():

    scores = pd.to_numeric(
        data[column],
        errors="coerce"
    )

    valid = scores.isin(allowed)

    print(f"{name}: {valid.sum()}/{len(data)} valid scores")

    if not valid.all():

        print(f"\nMissing or invalid scores: {name}")

        print(
            data.loc[
                ~valid,
                ["Joke ID", column]
            ].to_string(index=False)
        )

    # Preserve missing or invalid scores as NaN.
    data[name] = scores.where(valid)


# ============================================================
# 13. Check annotation consistency
# ============================================================

# Report discrepancies without modifying original scores.
# Claimed detection and correct detection may differ.

print("\nChecking detection consistency:")

for model in models:

    reported_column = f"{model} Pun Detected (Yes/No)"

    reported = (
        data[reported_column]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0})
    )

    scored = data[f"{model} Detection"]

    mismatch = (
        reported.notna()
        & scored.notna()
        & reported.ne(scored)
    )

    print(f"\n{model} detection discrepancies: {mismatch.sum()}")

    if mismatch.any():

        print(data.loc[mismatch, [
            "Joke ID",
            reported_column,
            f"{model} Detection"
        ]].to_string(index=False))

    print(
        "Unrecognized or missing reported detection values:",
        reported.isna().sum()
    )


# Compare the two GPT numeric detection columns.

gpt_other = pd.to_numeric(
    data["ChatGPT Pun Detection (0-1)"],
    errors="coerce"
)

mismatch = (
    gpt_other.notna()
    & data["GPT Detection"].notna()
    & gpt_other.ne(data["GPT Detection"])
)

print("\nGPT numeric detection discrepancies:", mismatch.sum())

if mismatch.any():

    print(data.loc[mismatch, [
        "Joke ID",
        "ChatGPT Pun Detection (0-1)",
        "GPT Detection"
    ]].to_string(index=False))

print("\nInvalid or missing secondary GPT detection scores:")
print((~gpt_other.isin([0, 1])).sum())

# The analysis uses the Detection Correct rubric columns.
# Discrepancies must be reviewed manually.


# ============================================================
# 14. Calculate combined explanation quality
# ============================================================

# Quality = Semantic Interpretation + Explanation Completeness
# Possible range: 0-4.
# Detection remains a separate control variable.

for model in models:

    data[f"{model} Quality"] = (
        data[f"{model} Accuracy"]
        + data[f"{model} Completeness"]
    )


# ============================================================
# 15. Display LLM explanation quality
# ============================================================

print("\nLLM explanation quality:")

print(data[[
    "Joke ID",
    "Mean Funniness",
    "Gemini Detection",
    "Gemini Accuracy",
    "Gemini Completeness",
    "Gemini Quality",
    "GPT Detection",
    "GPT Accuracy",
    "GPT Completeness",
    "GPT Quality"
]].head(10).to_string(index=False))

print("\nExplanation quality statistics:")

print(data[[
    "Gemini Accuracy",
    "Gemini Completeness",
    "Gemini Quality",
    "GPT Accuracy",
    "GPT Completeness",
    "GPT Quality"
]].describe())


# ============================================================
# 16. Pun detection statistics
# ============================================================

print("\nPun detection statistics:")

for model in models:

    detection = data[f"{model} Detection"].dropna()

    print(f"\n{model}:")
    print("Correctly detected:", (detection == 1).sum())
    print("Missed puns:", (detection == 0).sum())
    print("Detection accuracy:", detection.mean())


# ============================================================
# 17. Explanation quality distribution and ceiling effect
# ============================================================

print("\nExplanation quality distributions:")

for model in models:

    quality = data[f"{model} Quality"].dropna()

    print(f"\n{model}:")

    print(
        quality.value_counts()
        .reindex(range(5), fill_value=0)
        .sort_index()
    )

    if len(quality) > 0:

        perfect_count = (quality == 4).sum()
        perfect_percentage = perfect_count / len(quality) * 100

        print("Perfect explanations:", perfect_count)

        print(
            f"Percentage of perfect explanations: "
            f"{perfect_percentage:.2f}%"
        )


# ============================================================
# 18. Spearman correlation analysis
# ============================================================

# Analyze all jokes and correctly detected puns separately.

correlation_results = []

for model in models:

    for subset in ["All Jokes", "Correctly Detected"]:

        if subset == "Correctly Detected":

            subset_data = data[
                data[f"{model} Detection"] == 1
            ]

        else:

            subset_data = data

        for metric in metrics:

            column = f"{model} {metric}"

            valid_data = subset_data[
                ["Mean Funniness", column]
            ].dropna()

            # Correlation requires variation in both variables.

            if (
                len(valid_data) >= 3
                and valid_data["Mean Funniness"].nunique() > 1
                and valid_data[column].nunique() > 1
            ):

                rho, p_value = spearmanr(
                    valid_data["Mean Funniness"],
                    valid_data[column]
                )

            else:

                rho = np.nan
                p_value = np.nan

            correlation_results.append({
                "Model": model,
                "Subset": subset,
                "Metric": metric,
                "Sample Size": len(valid_data),
                "Spearman Rho": rho,
                "P-value": p_value
            })


correlation_df = pd.DataFrame(correlation_results)


# ============================================================
# 19. Holm multiple-testing correction for correlations
# ============================================================

# Correct across the 12 correlation tests.

valid_p = correlation_df["P-value"].notna()

correlation_df["Adjusted P-value"] = np.nan

if valid_p.any():

    correlation_df.loc[valid_p, "Adjusted P-value"] = (
        multipletests(
            correlation_df.loc[valid_p, "P-value"],
            alpha=ALPHA,
            method="holm"
        )[1]
    )


# ============================================================
# 20. Display correlation results
# ============================================================

print("\nSpearman correlation results:")

print(
    correlation_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 21. Multiple linear regression
# ============================================================

# Explanation Score =
#     intercept
#     + beta1 * Mean Funniness
#     + beta2 * Correct Pun Detection
#     + error
#
# The funniness coefficient measures the association
# between human funniness and explanation scores
# while controlling for pun detection.

regression_results = []

for model in models:

    for metric in metrics:

        outcome = f"{model} {metric}"
        detection = f"{model} Detection"

        valid_data = data[[
            "Mean Funniness",
            detection,
            outcome
        ]].dropna()

        X = valid_data[[
            "Mean Funniness",
            detection
        ]].astype(float)

        X = sm.add_constant(
            X,
            has_constant="add"
        )

        y = valid_data[outcome].astype(float)

        # Ensure regression coefficients are identifiable.

        if (
            len(valid_data) <= X.shape[1]
            or np.linalg.matrix_rank(X) < X.shape[1]
            or y.nunique() < 2
        ):

            print(f"\nCannot estimate: {model} {metric}")

            continue

        # HC3 heteroskedasticity-robust standard errors.

        result = sm.OLS(
            y,
            X
        ).fit(cov_type="HC3")

        # Extract unadjusted 95% confidence intervals.

        funniness_ci = result.conf_int().loc[
            "Mean Funniness"
        ]

        detection_ci = result.conf_int().loc[
            detection
        ]

        regression_results.append({
            "Model": model,
            "Metric": metric,
            "Sample Size": len(valid_data),

            "Intercept":
                result.params["const"],

            "Funniness Coefficient":
                result.params["Mean Funniness"],

            "Funniness Standard Error":
                result.bse["Mean Funniness"],

            "Funniness P-value":
                result.pvalues["Mean Funniness"],

            "Funniness CI Lower":
                funniness_ci.iloc[0],

            "Funniness CI Upper":
                funniness_ci.iloc[1],

            "Detection Coefficient":
                result.params[detection],

            "Detection Standard Error":
                result.bse[detection],

            "Detection P-value":
                result.pvalues[detection],

            "Detection CI Lower":
                detection_ci.iloc[0],

            "Detection CI Upper":
                detection_ci.iloc[1],

            "R-squared":
                result.rsquared,

            "Adjusted R-squared":
                result.rsquared_adj
        })

        print(f"\n{model} - {metric} regression:")

        print(result.summary())


regression_df = pd.DataFrame(regression_results)


# ============================================================
# 22. Holm correction for regression tests
# ============================================================

# Correct the six funniness coefficient p-values
# as a separate family of statistical tests.

if not regression_df.empty:

    valid_p = regression_df[
        "Funniness P-value"
    ].notna()

    regression_df["Adjusted P-value"] = np.nan

    if valid_p.any():

        regression_df.loc[
            valid_p,
            "Adjusted P-value"
        ] = multipletests(
            regression_df.loc[
                valid_p,
                "Funniness P-value"
            ],
            alpha=ALPHA,
            method="holm"
        )[1]


# ============================================================
# 23. Display regression results
# ============================================================

print("\nRegression results:")

if not regression_df.empty:

    print(
        regression_df[[
            "Model",
            "Metric",
            "Sample Size",
            "Funniness Coefficient",
            "Funniness P-value",
            "Adjusted P-value",
            "Funniness CI Lower",
            "Funniness CI Upper",
            "Detection Coefficient",
            "Detection P-value",
            "R-squared"
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

else:

    print("No valid regression models could be estimated.")


# ============================================================
# 24. Summarize statistical significance
# ============================================================

correlation_p = correlation_df[
    "Adjusted P-value"
].dropna()

significant_correlations = (
    correlation_p < ALPHA
).sum()

print("\nStatistical significance summary:")

print(
    f"Significant correlations after Holm correction: "
    f"{significant_correlations}/{len(correlation_p)}"
)

if not regression_df.empty:

    regression_p = regression_df[
        "Adjusted P-value"
    ].dropna()

    significant_regressions = (
        regression_p < ALPHA
    ).sum()

    print(
        f"Significant funniness regression coefficients "
        f"after Holm correction: "
        f"{significant_regressions}/{len(regression_p)}"
    )


# ============================================================
# 25. Save merged and processed dataset
# ============================================================

output_path = DATA_DIR / "rq4_merged.csv"

data.to_csv(
    output_path,
    index=False
)

print("\nMerged dataset saved to:", output_path)


# ============================================================
# 26. Save correlation results
# ============================================================

correlation_path = DATA_DIR / "rq4_correlations.csv"

correlation_df.to_csv(
    correlation_path,
    index=False
)

print("Correlation results saved to:", correlation_path)


# ============================================================
# 27. Save regression results
# ============================================================

regression_path = DATA_DIR / "rq4_regression.csv"

regression_df.to_csv(
    regression_path,
    index=False
)

print("Regression results saved to:", regression_path)


# ============================================================
# 28. Configure research visualizations
# ============================================================

figures_dir = DATA_DIR / "rq4_figures"
figures_dir.mkdir(parents=True, exist_ok=True)

colors = {
    "Gemini": "#3268B2",
    "GPT": "#16856B"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.15,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})


# ============================================================
# 29. Figure 1: Distribution of human funniness
# ============================================================

ratings = data["Mean Funniness"].dropna()

if ratings.empty:
    raise ValueError("No valid human funniness ratings.")

fig, ax = plt.subplots(figsize=(8, 4.8))

ax.hist(
    ratings,
    bins=np.linspace(1, 5, 21),
    color="#3268B2",
    edgecolor="white",
    linewidth=0.8,
    alpha=0.9
)

ax.axvline(
    ratings.mean(),
    color="#C75B39",
    linestyle="--",
    linewidth=2,
    label=f"Mean = {ratings.mean():.3f}"
)

ax.axvline(
    ratings.median(),
    color="#555555",
    linestyle=":",
    linewidth=2,
    label=f"Median = {ratings.median():.2f}"
)

ax.set_title(
    "Distribution of Human Funniness"
)

ax.set_xlabel(
    "Mean human funniness rating (1–5)"
)

ax.set_ylabel("Number of jokes")

# Preserve the full theoretical rating scale.
ax.set_xlim(1, 5)
ax.set_xticks(range(1, 6))

ax.legend(loc="upper right")

ax.text(
    0.98, 0.72,
    f"n = {len(ratings)} jokes\n"
    f"SD = {ratings.std():.3f}",
    transform=ax.transAxes,
    ha="right",
    va="top",
    color="#555555"
)

fig.tight_layout()

fig.savefig(
    figures_dir / "funniness_distribution.png"
)

plt.close(fig)


# ============================================================
# 30. Figure 2: Human funniness vs. explanation quality
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 4.8),
    sharey=True
)

for ax, model in zip(axes, models):

    counts = (
        data.groupby([
            "Mean Funniness",
            f"{model} Quality"
        ])
        .size()
        .reset_index(name="Count")
    )

    ax.scatter(
        counts["Mean Funniness"],
        counts[f"{model} Quality"],
        s=counts["Count"] * 15,
        color=colors[model],
        alpha=0.55,
        edgecolors=colors[model],
        linewidth=0.8
    )

    model_name = (
        "ChatGPT" if model == "GPT" else model
    )

    ax.set_title(model_name)
    ax.set_xlabel("Mean human funniness")

    # Dynamic limits based on observed ratings.
    ax.set_xlim(
        ratings.min() - 0.15,
        ratings.max() + 0.15
    )

    ax.set_ylim(-0.3, 4.4)
    ax.set_yticks(range(5))

    correlation = correlation_df.loc[
        (correlation_df["Model"] == model)
        & (correlation_df["Subset"] == "All Jokes")
        & (correlation_df["Metric"] == "Quality")
    ].iloc[0]

    ax.text(
        0.04, 0.05,
        f"Spearman ρ = {correlation['Spearman Rho']:.3f}\n"
        f"Unadjusted p = {correlation['P-value']:.3f}",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555"
    )

axes[0].set_ylabel("Explanation quality (0–4)")

# Bubble-size legend

handles = [
    axes[1].scatter(
        [], [],
        s=count * 15,
        color="#888888",
        alpha=0.55,
        label=str(count)
    )
    for count in [1, 5, 10, 20]
]

fig.legend(
    handles=handles,
    title="Number of overlapping jokes",
    loc="lower center",
    ncol=4,
    bbox_to_anchor=(0.5, 0.01)
)

fig.suptitle(
    "Human Funniness vs. LLM Explanation Quality",
    fontsize=15,
    fontweight="bold"
)

fig.tight_layout(
    rect=[0, 0.15, 1, 0.93]
)

fig.savefig(
    figures_dir / "funniness_vs_quality.png"
)

plt.close(fig)


# ============================================================
# 31. Figure 3: Spearman correlations
# ============================================================

correlation_plot = correlation_df.pivot(
    index=["Model", "Metric"],
    columns="Subset",
    values="Spearman Rho"
)

ordered_index = [
    (model, metric)
    for model in models
    for metric in metrics
]

correlation_plot = correlation_plot.reindex(
    ordered_index
)

correlation_plot.index = [
    f"{'ChatGPT' if model == 'GPT' else model}\n{metric}"
    for model, metric in correlation_plot.index
]

fig, ax = plt.subplots(figsize=(10, 5))

positions = np.arange(len(correlation_plot))
bar_width = 0.35

subsets = [
    ("All Jokes", "#3268B2", -bar_width / 2),
    ("Correctly Detected", "#E5A044", bar_width / 2)
]

for subset, color, offset in subsets:

    values = correlation_plot[subset].to_numpy(
        dtype=float
    )

    valid = np.isfinite(values)

    bars = ax.bar(
        positions[valid] + offset,
        values[valid],
        width=bar_width,
        color=color,
        label=subset
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

    # Undefined correlations are labeled rather than
    # incorrectly displayed as zero-valued bars.

    for position in positions[~valid]:

        ax.text(
            position + offset,
            0.01,
            "N/A",
            ha="center",
            fontsize=8
        )

ax.axhline(
    0,
    color="#555555",
    linewidth=1
)

ax.set_title(
    "Spearman Correlations with Human Funniness"
)

ax.set_ylabel("Spearman correlation (ρ)")
ax.set_xlabel("")

ax.set_xticks(positions)
ax.set_xticklabels(correlation_plot.index)

# Dynamic axis limits.

minimum = correlation_plot.min().min()
maximum = correlation_plot.max().max()

if np.isfinite(minimum) and np.isfinite(maximum):

    ax.set_ylim(
        min(0, minimum) - 0.05,
        max(0, maximum) + 0.07
    )

ax.tick_params(axis="x", rotation=0)

ax.legend(
    title=None,
    loc="upper right"
)

# Dynamic significance caption.

p_values = correlation_df[
    "Adjusted P-value"
].dropna()

caption = (
    f"{(p_values < ALPHA).sum()} of {len(p_values)} "
    f"correlations significant after Holm correction "
    f"(α = {ALPHA})."
)

fig.text(
    0.5, 0.01,
    caption,
    ha="center",
    fontsize=10,
    color="#555555"
)

fig.tight_layout(
    rect=[0, 0.05, 1, 1]
)

fig.savefig(
    figures_dir / "spearman_correlations.png"
)

plt.close(fig)


# ============================================================
# 32. Figure 4: Regression coefficient forest plot
# ============================================================

if not regression_df.empty:

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for i, (_, row) in enumerate(
        regression_df.iterrows()
    ):

        coefficient = row["Funniness Coefficient"]
        lower = row["Funniness CI Lower"]
        upper = row["Funniness CI Upper"]

        if not np.all(
            np.isfinite([coefficient, lower, upper])
        ):
            continue

        ax.errorbar(
            coefficient,
            i,
            xerr=[
                [coefficient - lower],
                [upper - coefficient]
            ],
            fmt="o",
            markersize=7,
            capsize=4,
            linewidth=2,
            color=colors[row["Model"]]
        )

    labels = [
        f"{'ChatGPT' if row['Model'] == 'GPT' else row['Model']} "
        f"{row['Metric']}"
        for _, row in regression_df.iterrows()
    ]

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.axvline(
        0,
        color="#555555",
        linestyle="--",
        linewidth=1.5
    )

    ax.set_title(
        "Funniness Association Controlling for Pun Detection"
    )

    ax.set_xlabel(
        "Regression coefficient with 95% confidence interval"
    )

    ax.grid(axis="y", visible=False)

    # Dynamic significance caption.

    p_values = regression_df[
        "Adjusted P-value"
    ].dropna()

    caption = (
        "Intervals are unadjusted. "
        f"{(p_values < ALPHA).sum()} of {len(p_values)} "
        "funniness coefficients significant after Holm correction."
    )

    fig.text(
        0.5, 0.01,
        caption,
        ha="center",
        fontsize=9,
        color="#555555"
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 1]
    )

    fig.savefig(
        figures_dir / "regression_coefficients.png"
    )

    plt.close(fig)


# ============================================================
# 33. Final analysis summary
# ============================================================

print("\n" + "=" * 60)
print("RQ4 ANALYSIS COMPLETE")
print("=" * 60)

print("\nTotal jokes analyzed:", len(data))

print(
    "Total valid human ratings:",
    data["Rating Count"].sum()
)

print(
    "Mean human funniness:",
    round(data["Mean Funniness"].mean(), 4)
)

print(
    "Mean human rating variance:",
    round(data["Rating Variance"].mean(), 4)
)

for model in models:

    print(f"\n{model}:")

    print(
        "Detection accuracy:",
        f"{data[f'{model} Detection'].mean():.2%}"
    )

    print(
        "Mean explanation quality:",
        round(data[f"{model} Quality"].mean(), 4)
    )

print("\nGenerated files:")

print(output_path)
print(correlation_path)
print(regression_path)

print("\nResearch visualizations saved to:")
print(figures_dir)

print("\nAnalysis completed successfully.")
