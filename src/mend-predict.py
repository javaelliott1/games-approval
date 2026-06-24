
# prediction_xgboost.py
# Input:  data/Mend-2020-2024/games_with_reception_windows.csv
# Output: data/Mend-2020-2024/games_predictions_xgboost.csv

from pathlib import Path
import ast
import re
import warnings

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


warnings.filterwarnings("ignore")

IN_PATH = Path("data/Mend-2020-2024/games_with_reception_windows.csv")
OUT_PATH = Path("data/Mend-2020-2024/games_predictions_xgboost.csv")

TARGET = "qualified_approval_90d"
WEIGHT_COL = "qualified_reviews_90d"
MIN_REVIEWS = 50
RANDOM_STATE = 42


# -----------------------------
# Helpers
# -----------------------------

def safe_literal(value):
    if pd.isna(value):
        return None
    if isinstance(value, (list, dict, tuple)):
        return value
    if not isinstance(value, str):
        return value

    value = value.strip()
    if value == "":
        return None

    try:
        return ast.literal_eval(value)
    except Exception:
        return value


def tokens_from_value(value):
    """
    Robustly extract text tokens from Steam metadata fields that may be:
    - list of strings
    - list of dicts
    - dict of tag -> score
    - comma-separated string
    - raw stringified Python object
    """
    value = safe_literal(value)

    if value is None:
        return []

    if isinstance(value, dict):
        return [str(k).lower().strip() for k in value.keys()]

    if isinstance(value, list):
        tokens = []
        for item in value:
            if isinstance(item, dict):
                for key in ["description", "name", "title", "category", "genre"]:
                    if key in item and item[key]:
                        tokens.append(str(item[key]).lower().strip())
                if not tokens:
                    tokens.extend(str(k).lower().strip() for k in item.keys())
            else:
                tokens.append(str(item).lower().strip())
        return [t for t in tokens if t]

    if isinstance(value, str):
        cleaned = re.sub(r"[\[\]{}'\":]", " ", value.lower())
        parts = re.split(r"[,;/|]+", cleaned)
        return [p.strip() for p in parts if p.strip()]

    return [str(value).lower().strip()]


def text_from_value(value):
    return " ".join(tokens_from_value(value))


def contains_token(value, pattern):
    text = text_from_value(value)
    return int(bool(re.search(pattern, text, flags=re.IGNORECASE)))


def count_tokens(value):
    return len(tokens_from_value(value))


def clean_price(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, str):
        value = value.replace("$", "").replace(",", "").strip()
        if value.lower() in {"free", "free to play", ""}:
            return 0.0
    try:
        return float(value)
    except Exception:
        return np.nan


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def metrics_frame(y_true, y_pred, label="overall"):
    return pd.DataFrame(
        {
            "segment": [label],
            "n": [len(y_true)],
            "mae": [mean_absolute_error(y_true, y_pred)],
            "rmse": [rmse(y_true, y_pred)],
            "mean_actual": [np.mean(y_true)],
            "mean_predicted": [np.mean(y_pred)],
        }
    )


def segment_metrics(df, segment_col):
    rows = []

    for value, part in df.groupby(segment_col, dropna=False):
        if len(part) < 25:
            continue

        rows.append(
            {
                "segment_variable": segment_col,
                "segment": value,
                "n": len(part),
                "mae": mean_absolute_error(part[TARGET], part["predicted_approval"]),
                "rmse": rmse(part[TARGET], part["predicted_approval"]),
                "mean_actual": part[TARGET].mean(),
                "mean_predicted": part["predicted_approval"].mean(),
            }
        )

    return pd.DataFrame(rows).sort_values(["segment_variable", "mae"])


# -----------------------------
# Load + prepare data
# -----------------------------

games = pd.read_csv(IN_PATH)

games["release_date"] = pd.to_datetime(games["release_date"], errors="coerce")
games["release_year"] = games["release_date"].dt.year
games["release_month"] = games["release_date"].dt.month

games["price_clean"] = games["price"].apply(clean_price)
games["discount_clean"] = pd.to_numeric(games.get("discount", 0), errors="coerce").fillna(0)
games["required_age_clean"] = pd.to_numeric(games.get("required_age", 0), errors="coerce").fillna(0)

# Keep only games with qualified reception target.
model_df = games[
    games[TARGET].notna()
    & games[WEIGHT_COL].notna()
    & (games[WEIGHT_COL] >= MIN_REVIEWS)
    & games["release_year"].notna()
].copy()

# -----------------------------
# Feature engineering
# -----------------------------

for col in ["genres", "categories", "tags", "supported_languages", "full_audio_languages"]:
    if col not in model_df.columns:
        model_df[col] = ""

model_df["genres_text"] = model_df["genres"].apply(text_from_value)
model_df["categories_text"] = model_df["categories"].apply(text_from_value)
model_df["tags_text"] = model_df["tags"].apply(text_from_value)

model_df["num_genres"] = model_df["genres"].apply(count_tokens)
model_df["num_categories"] = model_df["categories"].apply(count_tokens)
model_df["num_tags"] = model_df["tags"].apply(count_tokens)
model_df["num_supported_languages"] = model_df["supported_languages"].apply(count_tokens)
model_df["num_audio_languages"] = model_df["full_audio_languages"].apply(count_tokens)

model_df["short_description"] = model_df["short_description"].fillna("").astype(str)
model_df["about_the_game"] = model_df["about_the_game"].fillna("").astype(str)
model_df["detailed_description"] = model_df["detailed_description"].fillna("").astype(str)

model_df["short_description_len"] = model_df["short_description"].str.len()
model_df["about_the_game_len"] = model_df["about_the_game"].str.len()
model_df["detailed_description_len"] = model_df["detailed_description"].str.len()

model_df["store_text"] = (
    model_df["short_description"] + " "
    + model_df["about_the_game"] + " "
    + model_df["genres_text"] + " "
    + model_df["categories_text"] + " "
    + model_df["tags_text"]
)

# Segment / positioning features
model_df["is_indie"] = model_df.apply(
    lambda r: int("indie" in f"{r['genres_text']} {r['tags_text']}".lower()),
    axis=1,
)

model_df["is_free_to_play"] = (
    (model_df["price_clean"].fillna(0) == 0)
    | model_df["tags_text"].str.contains("free to play", case=False, na=False)
    | model_df["genres_text"].str.contains("free to play", case=False, na=False)
).astype(int)

model_df["is_multiplayer"] = model_df.apply(
    lambda r: contains_token(
        f"{r['categories_text']} {r['tags_text']}",
        r"multiplayer|co-op|coop|pvp|online",
    ),
    axis=1,
)

model_df["is_single_player"] = model_df.apply(
    lambda r: contains_token(
        f"{r['categories_text']} {r['tags_text']}",
        r"single-player|single player",
    ),
    axis=1,
)

model_df["is_early_access"] = model_df.apply(
    lambda r: contains_token(
        f"{r['categories_text']} {r['tags_text']}",
        r"early access",
    ),
    axis=1,
)

model_df["is_aaa_like_proxy"] = (
    (model_df["is_indie"] == 0)
    & (model_df["price_clean"].fillna(0) >= 39.99)
    & (model_df["num_supported_languages"] >= 8)
).astype(int)

model_df["price_bucket"] = pd.cut(
    model_df["price_clean"].fillna(0),
    bins=[-0.01, 0, 10, 30, 60, np.inf],
    labels=["free", "0-10", "10-30", "30-60", "60+"],
)

model_df["review_volume_bucket"] = pd.qcut(
    model_df[WEIGHT_COL],
    q=4,
    duplicates="drop",
)

# -----------------------------
# Train/test split
# -----------------------------
# Prefer time-based split.
# If 2024 has too few qualified games, use the latest 20% by release date.

model_df = model_df.sort_values("release_date").reset_index(drop=True)

test_candidate = model_df["release_year"] >= 2024

if test_candidate.sum() >= 100:
    train_idx = ~test_candidate
    test_idx = test_candidate
else:
    cutoff = int(len(model_df) * 0.8)
    train_idx = model_df.index < cutoff
    test_idx = model_df.index >= cutoff

train = model_df.loc[train_idx].copy()
test = model_df.loc[test_idx].copy()

print(f"Train games: {len(train):,}")
print(f"Test games:  {len(test):,}")


# -----------------------------
# Build design matrix
# -----------------------------

numeric_cols = [
    "price_clean",
    "discount_clean",
    "required_age_clean",
    "release_year",
    "release_month",
    "num_genres",
    "num_categories",
    "num_tags",
    "num_supported_languages",
    "num_audio_languages",
    "short_description_len",
    "about_the_game_len",
    "detailed_description_len",
    "is_indie",
    "is_free_to_play",
    "is_multiplayer",
    "is_single_player",
    "is_early_access",
    "is_aaa_like_proxy",
]

for col in numeric_cols:
    train[col] = pd.to_numeric(train[col], errors="coerce").fillna(0)
    test[col] = pd.to_numeric(test[col], errors="coerce").fillna(0)

scaler = StandardScaler()
X_train_num = scaler.fit_transform(train[numeric_cols])
X_test_num = scaler.transform(test[numeric_cols])

tag_vectorizer = TfidfVectorizer(
    max_features=800,
    min_df=3,
    ngram_range=(1, 2),
)

text_vectorizer = TfidfVectorizer(
    max_features=1200,
    min_df=3,
    ngram_range=(1, 2),
    stop_words="english",
)

X_train_tags = tag_vectorizer.fit_transform(
    train["genres_text"] + " " + train["categories_text"] + " " + train["tags_text"]
)
X_test_tags = tag_vectorizer.transform(
    test["genres_text"] + " " + test["categories_text"] + " " + test["tags_text"]
)

X_train_text = text_vectorizer.fit_transform(train["store_text"])
X_test_text = text_vectorizer.transform(test["store_text"])

X_train = hstack([X_train_num, X_train_tags, X_train_text])
X_test = hstack([X_test_num, X_test_tags, X_test_text])

y_train = train[TARGET].astype(float)
y_test = test[TARGET].astype(float)

sample_weight = np.log1p(train[WEIGHT_COL].astype(float))


# -----------------------------
# Fit XGBoost
# -----------------------------

model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=800,
    learning_rate=0.03,
    max_depth=4,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=2.0,
    min_child_weight=5,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

model.fit(
    X_train,
    y_train,
    sample_weight=sample_weight,
    eval_set=[(X_test, y_test)],
    verbose=False,
)

test["predicted_approval"] = model.predict(X_test).clip(0, 1)
test["prediction_error"] = test["predicted_approval"] - test[TARGET]
test["absolute_error"] = test["prediction_error"].abs()
test["expectation_gap"] = test[TARGET] - test["predicted_approval"]


# -----------------------------
# Evaluation
# -----------------------------

overall = metrics_frame(
    test[TARGET],
    test["predicted_approval"],
    label="overall_test",
)

print("\nOverall test metrics")
print(overall.to_string(index=False))

segment_cols = [
    "is_indie",
    "is_free_to_play",
    "is_multiplayer",
    "is_single_player",
    "is_early_access",
    "is_aaa_like_proxy",
    "release_year",
    "price_bucket",
    "review_volume_bucket",
]

segment_results = pd.concat(
    [segment_metrics(test, col) for col in segment_cols],
    ignore_index=True,
)

print("\nSegment metrics")
print(segment_results.to_string(index=False))


# -----------------------------
# Save predictions
# -----------------------------

keep_cols = [
    "appid",
    "name",
    "release_date",
    TARGET,
    WEIGHT_COL,
    "predicted_approval",
    "expectation_gap",
    "prediction_error",
    "absolute_error",
    "price_clean",
    "release_year",
    "is_indie",
    "is_free_to_play",
    "is_multiplayer",
    "is_single_player",
    "is_early_access",
    "is_aaa_like_proxy",
    "genres",
    "tags",
]

test[keep_cols].to_csv(OUT_PATH, index=False)
print(f"\nSaved predictions to: {OUT_PATH}")


# -----------------------------
# Interesting tables
# -----------------------------

print("\nBiggest overperformers")
print(
    test.sort_values("expectation_gap", ascending=False)
    [["name", TARGET, "predicted_approval", "expectation_gap", WEIGHT_COL]]
    .head(15)
    .to_string(index=False)
)

print("\nBiggest underperformers")
print(
    test.sort_values("expectation_gap", ascending=True)
    [["name", TARGET, "predicted_approval", "expectation_gap", WEIGHT_COL]]
    .head(15)
    .to_string(index=False)
)

print("\nLargest misses")
print(
    test.sort_values("absolute_error", ascending=False)
    [["name", TARGET, "predicted_approval", "absolute_error", WEIGHT_COL]]
    .head(15)
    .to_string(index=False)
)


# -----------------------------
# Diagnostic plots
# -----------------------------

sns.set_theme(style="whitegrid", context="notebook")

plt.figure(figsize=(7, 6))
sns.scatterplot(
    data=test,
    x=TARGET,
    y="predicted_approval",
    size=WEIGHT_COL,
    alpha=0.45,
    legend=False,
)
plt.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
plt.xlabel("Actual qualified approval")
plt.ylabel("Predicted approval")
plt.title("XGBoost Predicted vs Actual Steam Reception")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.histplot(test["expectation_gap"], bins=40, kde=True)
plt.axvline(0, color="black", linestyle="--", linewidth=1)
plt.xlabel("Expectation gap: actual - predicted")
plt.title("Distribution of Reception Expectation Gaps")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=test,
    x="is_indie",
    y="absolute_error",
)
plt.xlabel("Is indie")
plt.ylabel("Absolute error")
plt.title("Prediction Error by Indie Status")
plt.tight_layout()
plt.show()