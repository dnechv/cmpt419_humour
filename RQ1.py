import json
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"

# Load SemEval dataset
semeval = pd.read_json(
    DATA_DIR / "semeval2017_task7_pun.json",
    lines=True
)

# Load ExPUNations dataset
with open(DATA_DIR / "expunations_annotated_full.json",
          encoding="utf-8") as f:
    expunations = pd.DataFrame(json.load(f))

# Merge datasets using joke IDs
df = semeval.merge(
    expunations,
    left_on="id",
    right_on="ID",
    how="inner",
    validate="one_to_one"
)

# Inspect the merged dataset
print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nPun labels:")
print(df["label"].value_counts())

print("\nPun types:")
print(df["type"].value_counts())

print("\nSample human joke votes:")
print(df["Is a Joke?"].head(10))

########################################################
# Keep only texts labeled as puns
df = df[df["label"] == 1].copy()
print("\nNumber of puns:", len(df))

########################################################
# To check whether all jokes have five human annotations or whether some have fewer
# Extract valid human votes
df["valid_votes"] = df["Is a Joke?"].apply(
    lambda votes: [v for v in votes if v in [0, 1]]
    if isinstance(votes, list) else []
)

# Count the number of valid votes
df["num_votes"] = df["valid_votes"].apply(len)

print("\nNumber of valid votes per joke:")
print(df["num_votes"].value_counts().sort_index())

########################################################
# Keep jokes with at least 3 valid votes
df = df[df["num_votes"] >= 3].copy()

# Create the response variable
df["human_disagreement"] = df["valid_votes"].apply(
    lambda votes: int(0 in votes and 1 in votes)
)

print("\nHuman disagreement counts:")
print(df["human_disagreement"].value_counts())

print("\nHuman disagreement percentages:")
print(df["human_disagreement"].value_counts(normalize=True) * 100)

print("\nFinal dataset shape:", df.shape)

print("\nSample results:")
print(df[["Is a Joke?", "human_disagreement"]].head(10))

########################################################
############# Extract basic linguistic features ########
import re

# Tokenize each joke into words
df["words"] = df["text"].apply(
    lambda text: re.findall(r"\b\w+\b", text.lower())
)

# Word count
df["word_count"] = df["words"].apply(len)

# Character count
df["character_count"] = df["text"].apply(len)

# Average word length
df["avg_word_length"] = df["words"].apply(
    lambda words: np.mean([len(w) for w in words])
    if words else 0
)

# Lexical diversity
df["lexical_diversity"] = df["words"].apply(
    lambda words: len(set(words)) / len(words)
    if words else 0
)

# Punctuation count
df["punctuation_count"] = df["text"].apply(
    lambda text: len(re.findall(r"[^\w\s]", text))
)

# Presence of a question mark
df["has_question"] = df["text"].apply(
    lambda text: int("?" in text)
)

# Presence of an exclamation mark
df["has_exclamation"] = df["text"].apply(
    lambda text: int("!" in text)
)

# Inspect extracted features
features = [
    "word_count",
    "character_count",
    "avg_word_length",
    "lexical_diversity",
    "punctuation_count",
    "has_question",
    "has_exclamation"
]

print("\nExtracted linguistic features:")
print(df[features].head(10))

print("\nFeature summary:")
print(df[features].describe().round(2))

########################################################
############ Extract lexical ambiguity ############
import nltk
from nltk.corpus import wordnet as wn
from nltk.corpus import stopwords
from functools import lru_cache

nltk.download("wordnet")
nltk.download("stopwords")

stop_words = set(stopwords.words("english"))

# Count possible dictionary senses of a word
@lru_cache(maxsize=None)
def count_meanings(word):
    return len(wn.synsets(word))

# Extract content words
df["content_words"] = df["words"].apply(
    lambda words: [
        w for w in words
        if w.isalpha() and w not in stop_words
    ]
)

# Get the number of senses for each recognized content word
df["word_meanings"] = df["content_words"].apply(
    lambda words: [
        count_meanings(w) for w in words
        if count_meanings(w) > 0
    ]
)

# Average lexical ambiguity
df["avg_ambiguity"] = df["word_meanings"].apply(
    lambda meanings: np.mean(meanings)
    if meanings else np.nan
)

# Maximum lexical ambiguity
df["max_ambiguity"] = df["word_meanings"].apply(
    lambda meanings: max(meanings)
    if meanings else np.nan
)

# Proportion of ambiguous words
df["ambiguous_word_ratio"] = df["word_meanings"].apply(
    lambda meanings: sum(m > 1 for m in meanings) / len(meanings)
    if meanings else np.nan
)

ambiguity_features = [
    "avg_ambiguity",
    "max_ambiguity",
    "ambiguous_word_ratio"
]

print("\nLexical ambiguity features:")
print(df[ambiguity_features].head(10))

print("\nLexical ambiguity summary:")
print(df[ambiguity_features].describe().round(2))

print("\nMissing ambiguity values:")
print(df[ambiguity_features].isna().sum())


########################################################
###### Extract readability and structural features #####
import textstat

# Flesch Reading Ease score
df["readability"] = df["text"].apply(
    textstat.flesch_reading_ease
)

# Sentence count
df["sentence_count"] = df["text"].apply(
    textstat.sentence_count
)

# Encode pun type
# 0 = homographic, 1 = heterographic
df["pun_type"] = df["type"].map({
    "homographic": 0,
    "heterographic": 1
})

structural_features = [
    "readability",
    "sentence_count",
    "pun_type"
]

print("\nStructural features:")
print(df[structural_features].head(10))

print("\nStructural feature summary:")
print(df[structural_features].describe().round(2))

print("\nPun type counts:")
print(df["type"].value_counts())

print("\nMissing structural values:")
print(df[structural_features].isna().sum())

########################################################
######### Extract grammatical features ###############
# Download the POS tagger
nltk.download("averaged_perceptron_tagger_eng")

# Assign grammatical tags to words
df["pos_tags"] = df["words"].apply(nltk.pos_tag)

# Noun ratio
df["noun_ratio"] = df["pos_tags"].apply(
    lambda tags: sum(tag.startswith("NN") for word, tag in tags)
    / len(tags) if tags else 0
)

# Verb ratio
df["verb_ratio"] = df["pos_tags"].apply(
    lambda tags: sum(tag.startswith("VB") for word, tag in tags)
    / len(tags) if tags else 0
)

# Adjective ratio
df["adjective_ratio"] = df["pos_tags"].apply(
    lambda tags: sum(tag.startswith("JJ") for word, tag in tags)
    / len(tags) if tags else 0
)

grammatical_features = [
    "noun_ratio",
    "verb_ratio",
    "adjective_ratio"
]

print("\nGrammatical features:")
print(df[grammatical_features].head(10))

print("\nGrammatical feature summary:")
print(df[grammatical_features].describe().round(2))

print("\nMissing grammatical values:")
print(df[grammatical_features].isna().sum())

########################################################
######### Data quality checks ###############
# Combine all extracted features
all_features = (
    features
    + ambiguity_features
    + structural_features
    + grammatical_features
)

print("\nTotal number of predictors:", len(all_features))
print("\nAll predictors:")
print(all_features)

# Check missing values
print("\nMissing feature values:")
print(df[all_features].isna().sum())

# Check infinite values
print("\nInfinite values:")
print(np.isinf(df[all_features]).sum())

# Check duplicate IDs
print("\nDuplicate IDs:")
print(df["id"].duplicated().sum())

# Check duplicate texts
print("\nDuplicate texts:")
print(df["text"].duplicated().sum())

# Check number of unique values per feature
print("\nUnique values per feature:")
print(df[all_features].nunique())

########################################################
######### Training & testing split ###############
from sklearn.model_selection import train_test_split

# Predictor variables
X = df[all_features]

# Response variable
y = df["human_disagreement"]

print("\nX shape:", X.shape)
print("Y shape:", y.shape)

# Split into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=2003,
    stratify=y
)

print("\nTraining set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

print("\nTraining class distribution (%):")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting class distribution (%):")
print(y_test.value_counts(normalize=True) * 100)

########################################################
######### Exploratory Data Analysis (EDA) ###############
# Combine training predictors and response for EDA
train_df = X_train.copy()
train_df["human_disagreement"] = y_train

print("\nTraining EDA dataset shape:", train_df.shape)

# Compare disagreement by pun type
pun_comparison = pd.crosstab(
    train_df["pun_type"],
    train_df["human_disagreement"]
)

pun_comparison.index = ["Homographic", "Heterographic"]
pun_comparison.columns = ["Agreement", "Disagreement"]

print("\nHuman disagreement by pun type:")
print(pun_comparison)

# Calculate percentages within each pun type
pun_percentages = pun_comparison.div(
    pun_comparison.sum(axis=1), axis=0
) * 100

print("\nDisagreement percentages by pun type:")
print(pun_percentages.round(2))

import matplotlib.pyplot as plt

pun_percentages.plot(
    kind="bar",
    stacked=True,
    color=["#4C78A8", "#F28E2B"],
    figsize=(7, 5)
)

plt.title("Human Disagreement by Pun Type")
plt.xlabel("Pun Type")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=0)
plt.legend(title="Human Response")
plt.tight_layout()

plt.savefig("disagreement_by_pun_type.png", dpi=300)
plt.show()

# Compare average feature values by disagreement
feature_comparison = train_df.groupby(
    "human_disagreement"
)[all_features].mean().T

feature_comparison.columns = [
    "Agreement",
    "Disagreement"
]

# Calculate the difference between the groups
feature_comparison["Difference"] = (
    feature_comparison["Disagreement"]
    - feature_comparison["Agreement"]
)

print("\nLinguistic feature comparison:")
print(feature_comparison.round(3))

# Standardized feature differences
# Separate agreement and disagreement groups
agreement = train_df[train_df["human_disagreement"] == 0]
disagreement = train_df[train_df["human_disagreement"] == 1]

# Calculate standardized mean differences
standardized_differences = {}

for feature in all_features:

    group0 = agreement[feature]
    group1 = disagreement[feature]

    pooled_sd = np.sqrt(
        ((len(group0) - 1) * group0.var()
         + (len(group1) - 1) * group1.var())
        / (len(group0) + len(group1) - 2)
    )

    standardized_differences[feature] = (
        (group1.mean() - group0.mean()) / pooled_sd
        if pooled_sd > 0 else 0
    )

standardized_differences = pd.Series(
    standardized_differences
).sort_values()

print("\nStandardized mean differences:")
print(standardized_differences.round(3))

# Blue = higher in agreement
# Orange = higher in disagreement
colors = [
    "#F28E2B" if value > 0 else "#4C78A8"
    for value in standardized_differences
]

plt.figure(figsize=(10, 7))

standardized_differences.plot(
    kind="barh",
    color=colors
)

plt.axvline(0, color="black", linewidth=1)

plt.title("Standardized Linguistic Feature Differences")
plt.xlabel("Standardized Mean Difference (Cohen's d)")
plt.ylabel("Linguistic Feature")

from matplotlib.patches import Patch

plt.legend(
    handles=[
        Patch(color="#4C78A8", label="Higher in agreement"),
        Patch(color="#F28E2B", label="Higher in disagreement")
    ],
    loc="lower right"
)

plt.yticks(
    ticks=range(len(standardized_differences)),
    labels=[
        name.replace("_", " ").capitalize()
        for name in standardized_differences.index
    ]
)

plt.xlim(-0.3, 0.3)

plt.tight_layout()
plt.savefig("standardized_feature_differences.png", dpi=300)
plt.show()

########################################################
################# Correlation analysis #################
import seaborn as sns

# Calculate correlations using training data
correlation_matrix = X_train.corr()

plt.figure(figsize=(14, 11))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap=sns.diverging_palette(240, 30, as_cmap=True),
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5,
    annot_kws={"size": 8}
)

plt.title("Correlation Between Linguistic Features")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig("correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nHighly correlated feature pairs:")

for i in range(len(all_features)):
    for j in range(i + 1, len(all_features)):

        feature1 = all_features[i]
        feature2 = all_features[j]

        corr = correlation_matrix.loc[feature1, feature2]

        if abs(corr) >= 0.8:
            print(f"{feature1} and {feature2}: {corr:.3f}")

########################################################
########## Create the selected feature sets ###########
# Remove redundant features for Logistic Regression
removed_features = [
    "character_count",
    "max_ambiguity"
]

lr_features = [
    feature for feature in all_features
    if feature not in removed_features
]

# Logistic Regression datasets
X_train_lr = X_train[lr_features]
X_test_lr = X_test[lr_features]

# Random Forest datasets
X_train_rf = X_train.copy()
X_test_rf = X_test.copy()

print("\nLogistic Regression predictors:", len(lr_features))
print("Random Forest predictors:", len(all_features))

print("\nLogistic Regression training shape:", X_train_lr.shape)
print("Logistic Regression testing shape:", X_test_lr.shape)

print("\nRandom Forest training shape:", X_train_rf.shape)
print("Random Forest testing shape:", X_test_rf.shape)

########################################################
############## Majority-class baseline ###############
# Create baseline predictions
from sklearn.dummy import DummyClassifier

# Fit majority-class baseline
baseline = DummyClassifier(
    strategy="most_frequent"
)

baseline.fit(X_train, y_train)

# Generate predictions
baseline_pred = baseline.predict(X_test)

print("\nMajority class:", baseline.classes_[
    np.argmax(baseline.class_prior_)
])

print("\nBaseline prediction counts:")
print(pd.Series(baseline_pred).value_counts())

########################################################
######### Create a model evaluation function ###########
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

def evaluate_model(y_true, y_pred, y_prob):

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }

# Predicted probabilities of disagreement
baseline_prob = baseline.predict_proba(X_test)[:, 1]

# Evaluate baseline
baseline_results = evaluate_model(
    y_test,
    baseline_pred,
    baseline_prob
)

print("\nBaseline performance:")
print(pd.Series(baseline_results).round(4))

print("\nBaseline confusion matrix:")
print(confusion_matrix(y_test, baseline_pred))

########################################################
######### Logistic Regression ###########
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Logistic Regression pipeline
lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=1000,
        random_state=2003
    ))
])

# Hyperparameter grid
lr_grid = {
    "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"]
}

# Stratified 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=2003
)

# Grid search
lr_search = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_grid,
    scoring="balanced_accuracy",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

# Fit using training data only
lr_search.fit(X_train_lr, y_train)

print("\nBest Logistic Regression parameters:")
print(lr_search.best_params_)

print("\nBest CV balanced accuracy:")
print(round(lr_search.best_score_, 4))

lr_cv_results = pd.DataFrame(lr_search.cv_results_)

print("\nLogistic Regression CV results:")

print(
    lr_cv_results[[
        "param_model__C",
        "param_model__class_weight",
        "mean_train_score",
        "mean_test_score",
        "std_test_score",
        "rank_test_score"
    ]].sort_values("rank_test_score").round(4)
)

# save the selected Logistic Regression model
best_lr = lr_search.best_estimator_


########################################################
################# Random Forest ###################
from sklearn.ensemble import RandomForestClassifier

# Random Forest model
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=2003
)

# Hyperparameter grid
rf_grid = {
    "max_features": [2, 4, 8],
    "max_depth": [3, 5, 10, None],
    "min_samples_leaf": [5, 10, 20],
    "class_weight": [None, "balanced"]
}

# Grid search with the same CV folds
rf_search = GridSearchCV(
    estimator=rf,
    param_grid=rf_grid,
    scoring="balanced_accuracy",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

# Fit using training data only
rf_search.fit(X_train_rf, y_train)

print("\nBest Random Forest parameters:")
print(rf_search.best_params_)

print("\nBest RF CV balanced accuracy:")
print(round(rf_search.best_score_, 4))

rf_cv_results = pd.DataFrame(rf_search.cv_results_)

print("\nTop 10 Random Forest configurations:")

print(
    rf_cv_results[[
        "param_max_features",
        "param_max_depth",
        "param_min_samples_leaf",
        "param_class_weight",
        "mean_train_score",
        "mean_test_score",
        "std_test_score",
        "rank_test_score"
    ]].sort_values("rank_test_score").head(10).round(4)
)

# Save the selected model
best_rf = rf_search.best_estimator_

# Extract results for the best Random Forest
best_rf_index = rf_search.best_index_

rf_train_score = rf_search.cv_results_[
    "mean_train_score"
][best_rf_index]

rf_validation_score = rf_search.best_score_

print("\nBest Random Forest training score:")
print(round(rf_train_score, 4))

print("\nBest Random Forest validation score:")
print(round(rf_validation_score, 4))

print("\nRandom Forest train-validation gap:")
print(round(rf_train_score - rf_validation_score, 4))

########################################################
################# Final Test Set ###################
# Logistic Regression predictions
lr_pred = best_lr.predict(X_test_lr)
lr_prob = best_lr.predict_proba(X_test_lr)[:, 1]

# Random Forest predictions
rf_pred = best_rf.predict(X_test_rf)
rf_prob = best_rf.predict_proba(X_test_rf)[:, 1]

# Evaluate Logistic Regression
lr_results = evaluate_model(
    y_test,
    lr_pred,
    lr_prob
)

# Evaluate Random Forest
rf_results = evaluate_model(
    y_test,
    rf_pred,
    rf_prob
)

# Compare all three models
model_comparison = pd.DataFrame({
    "Baseline": baseline_results,
    "Logistic Regression": lr_results,
    "Random Forest": rf_results
}).T

print("\nFinal test set model comparison:")
print(model_comparison.round(4).to_string())

# Save results for the report
model_comparison.to_csv(
    "model_comparison.csv"
)

print("\nBaseline confusion matrix:")
print(confusion_matrix(y_test, baseline_pred))

print("\nLogistic Regression confusion matrix:")
print(confusion_matrix(y_test, lr_pred))

print("\nRandom Forest confusion matrix:")
print(confusion_matrix(y_test, rf_pred))

print("\nBaseline confusion matrix:")
print(confusion_matrix(y_test, baseline_pred))

print("\nLogistic Regression confusion matrix:")
print(confusion_matrix(y_test, lr_pred))

print("\nRandom Forest confusion matrix:")
print(confusion_matrix(y_test, rf_pred))

# Model performance comparison
# Select the main evaluation metrics
plot_metrics = model_comparison[[
    "Accuracy",
    "Balanced Accuracy",
    "ROC-AUC"
]]

ax = plot_metrics.T.plot(
    kind="bar",
    figsize=(10, 6),
    color=["#9CA3AF", "#4C78A8", "#F28E2B"],
    width=0.75
)

# Add values above bars
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=3)

plt.title("Model Performance on the Test Set")
plt.ylabel("Score")
plt.xlabel("")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="upper center", ncol=3)
plt.tight_layout()

plt.savefig(
    "model_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Confusion matrix visualization
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

predictions = {
    "Baseline": baseline_pred,
    "Logistic Regression": lr_pred,
    "Random Forest": rf_pred
}

for ax, (name, pred) in zip(axes, predictions.items()):

    cm = confusion_matrix(y_test, pred)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        vmin=0,
        vmax=228,
        cbar=False,
        square=True,
        xticklabels=["Agreement", "Disagreement"],
        yticklabels=["Agreement", "Disagreement"],
        ax=ax
    )

    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.tick_params(axis="y", rotation=0)

plt.suptitle("Confusion Matrices on the Test Set")
plt.tight_layout()

plt.savefig(
    "confusion_matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ROC curves
from sklearn.metrics import roc_curve

plt.figure(figsize=(8, 6))

# Logistic Regression
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_prob)

plt.plot(
    lr_fpr,
    lr_tpr,
    color="#4C78A8",
    linewidth=2,
    label=f"Logistic Regression (AUC = {lr_results['ROC-AUC']:.3f})"
)

# Random Forest
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)

plt.plot(
    rf_fpr,
    rf_tpr,
    color="#F28E2B",
    linewidth=2,
    label=f"Random Forest (AUC = {rf_results['ROC-AUC']:.3f})"
)

# No-skill benchmark
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Baseline (AUC = 0.500)"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves for Human Disagreement Prediction")
plt.legend(loc="lower right")
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    "roc_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

########################################################
####### Logistic Regression coefficient analysis ######
# Extract Logistic Regression coefficients
lr_coefficients = pd.DataFrame({
    "Feature": lr_features,
    "Coefficient": best_lr.named_steps["model"].coef_[0]
})

# Calculate absolute coefficient magnitude
lr_coefficients["Absolute Coefficient"] = (
    lr_coefficients["Coefficient"].abs()
)

# Sort by importance
lr_coefficients = lr_coefficients.sort_values(
    "Absolute Coefficient",
    ascending=False
)

print("\nLogistic Regression coefficients:")
print(lr_coefficients.round(4).to_string(index=False))

# Sort coefficients for visualization
coef_plot = lr_coefficients.sort_values("Coefficient")

# Format feature names
feature_labels = (
    coef_plot["Feature"]
    .str.replace("_", " ")
    .str.title()
)

# Assign colors based on coefficient direction
colors = [
    "#4C78A8" if coef < 0 else "#F28E2B"
    for coef in coef_plot["Coefficient"]
]

plt.figure(figsize=(10, 7))

bars = plt.barh(
    feature_labels,
    coef_plot["Coefficient"],
    color=colors
)

plt.axvline(0, color="gray", linestyle="--")

plt.xlabel("Standardized Logistic Regression Coefficient")
plt.ylabel("Linguistic Feature")
plt.title("Linguistic Predictors of Human Disagreement")

plt.bar_label(bars, fmt="%.3f", padding=3)
plt.margins(x=0.20)

plt.tight_layout()

plt.savefig(
    "logistic_regression_coefficients.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Random Forest permutation feature importance
from sklearn.inspection import permutation_importance

rf_permutation = permutation_importance(
    best_rf,
    X_test_rf,
    y_test,
    scoring="balanced_accuracy",
    n_repeats=50,
    random_state=2003,
    n_jobs=-1
)

rf_importance = pd.DataFrame({
    "Feature": all_features,
    "Importance": rf_permutation.importances_mean,
    "Std": rf_permutation.importances_std
})

rf_importance = rf_importance.sort_values(
    "Importance",
    ascending=False
)

print("\nRandom Forest permutation importance:")
print(rf_importance.round(4).to_string(index=False))

importance_plot = rf_importance.sort_values("Importance")

feature_labels = (
    importance_plot["Feature"]
    .str.replace("_", " ")
    .str.title()
)

colors = [
    "#4C78A8" if value < 0 else "#F28E2B"
    for value in importance_plot["Importance"]
]

plt.figure(figsize=(10, 8))

plt.barh(
    feature_labels,
    importance_plot["Importance"],
    xerr=importance_plot["Std"],
    color=colors,
    capsize=3
)

plt.axvline(0, color="gray", linestyle="--")

plt.xlabel("Mean Decrease in Balanced Accuracy")
plt.ylabel("Linguistic Feature")
plt.title("Random Forest Permutation Feature Importance")

plt.tight_layout()

plt.savefig(
    "random_forest_permutation_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# CI for predictive performance
def bootstrap_ci(y_true, y_pred, y_prob, B=2000):

    rng = np.random.default_rng(2003)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    # Separate observations by class
    idx_0 = np.where(y_true == 0)[0]
    idx_1 = np.where(y_true == 1)[0]

    balanced_scores = []
    auc_scores = []

    for b in range(B):

        # Sample with replacement within each class
        sample_0 = rng.choice(
            idx_0, size=len(idx_0), replace=True
        )

        sample_1 = rng.choice(
            idx_1, size=len(idx_1), replace=True
        )

        idx = np.concatenate([sample_0, sample_1])

        # Calculate performance
        balanced_scores.append(
            balanced_accuracy_score(
                y_true[idx], y_pred[idx]
            )
        )

        auc_scores.append(
            roc_auc_score(
                y_true[idx], y_prob[idx]
            )
        )

    return {
        "Balanced Accuracy Lower":
            np.percentile(balanced_scores, 2.5),

        "Balanced Accuracy Upper":
            np.percentile(balanced_scores, 97.5),

        "ROC-AUC Lower":
            np.percentile(auc_scores, 2.5),

        "ROC-AUC Upper":
            np.percentile(auc_scores, 97.5)
    }

lr_ci = bootstrap_ci(
    y_test, lr_pred, lr_prob
)

rf_ci = bootstrap_ci(
    y_test, rf_pred, rf_prob
)

ci_comparison = pd.DataFrame({
    "Logistic Regression": lr_ci,
    "Random Forest": rf_ci
}).T

print("\n95% Bootstrap Confidence Intervals:")
print(ci_comparison.round(4).to_string())

# Visualize bootstrap confidence intervals
fig, ax = plt.subplots(figsize=(9, 5))

models = ["Logistic Regression", "Random Forest"]
metrics = ["Balanced Accuracy", "ROC-AUC"]
colors = ["#4C78A8", "#F28E2B"]

positions = [3, 2, 1, 0]
labels = []
i = 0

for model, color in zip(models, colors):
    for metric in metrics:

        score = model_comparison.loc[model, metric]
        lower = ci_comparison.loc[model, metric + " Lower"]
        upper = ci_comparison.loc[model, metric + " Upper"]

        ax.errorbar(
            score,
            positions[i],
            xerr=[[score - lower], [upper - score]],
            fmt="o",
            color=color,
            capsize=5,
            markersize=7,
            linewidth=2
        )

        labels.append(f"{model} - {metric}")
        i += 1

# No-skill benchmark
ax.axvline(
    0.5,
    color="gray",
    linestyle="--",
    label="No-skill benchmark"
)

ax.set_yticks(positions)
ax.set_yticklabels(labels)
ax.set_xlabel("Performance Score")
ax.set_title("95% Bootstrap Confidence Intervals")
ax.set_xlim(0.45, 0.67)
ax.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    "bootstrap_confidence_intervals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()