# https://data.mendeley.com/datasets/jxy85cr3th/2

from pathlib import Path
from datetime import timedelta
import json

import polars as pl
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


GAMES_PATH = Path("data/Mend-2020-2024/games.json")
REVIEWS_DIR = Path("data/Mend-2020-2024/game Reviews/Game Reviews")
OUT_PATH = Path("data/Mend-2020-2024/games_with_reception_windows.csv")

MIN_DISCOVERY_REVIEWS = 50
WINDOW_DAYS = 90


def load_games(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for appid, info in data.items():
        row = {"appid": int(appid)}
        row.update(info)
        rows.append(row)

    games = pd.DataFrame(rows)
    games["release_date"] = pd.to_datetime(games["release_date"], errors="coerce")
    return games


def build_review_file_lookup(reviews_dir: Path) -> dict[int, Path]:
    """
    Review files look like:
        1145360_56360.csv

    The first part is the Steam appid.
    """
    lookup = {}

    for path in reviews_dir.glob("*.csv"):
        try:
            appid = int(path.stem.split("_")[0])
        except ValueError:
            continue

        lookup[appid] = path

    return lookup


def load_reviews(path: Path) -> pd.DataFrame:
    reviews = (
        pl.read_csv(path, ignore_errors=True)
        .with_columns(
            pl.col("post_date")
            .str.strptime(pl.Date, format="%B %d, %Y", strict=False)
            .alias("post_date"),
            (pl.col("recommend") == "Recommended")
            .cast(pl.Int8)
            .alias("is_recommended"),
        )
        .filter(pl.col("post_date").is_not_null())
        .select(["post_date", "is_recommended"])
        .sort("post_date")
    )

    df = reviews.to_pandas()
    df["post_date"] = pd.to_datetime(df["post_date"])
    return df


def approval_rate(df: pd.DataFrame) -> float | None:
    if len(df) == 0:
        return None

    return float(df["is_recommended"].mean())


def compute_reception_windows(
    review_path: Path | None,
    release_date: pd.Timestamp,
    min_reviews: int = MIN_DISCOVERY_REVIEWS,
    window_days: int = WINDOW_DAYS,
) -> dict:
    if review_path is None:
        return {
            "has_review_file": False,
            "launch_approval_90d": None,
            "launch_reviews_90d": 0,
            "qualified_approval_90d": None,
            "qualified_reviews_90d": 0,
            "discovery_lag_days": None,
            "reached_qualified_threshold": False,
        }

    if pd.isna(release_date):
        return {
            "has_review_file": True,
            "launch_approval_90d": None,
            "launch_reviews_90d": 0,
            "qualified_approval_90d": None,
            "qualified_reviews_90d": 0,
            "discovery_lag_days": None,
            "reached_qualified_threshold": False,
        }

    reviews = load_reviews(review_path)

    release_date = pd.Timestamp(release_date).normalize()
    launch_end = release_date + timedelta(days=window_days)

    post_release = reviews[reviews["post_date"] >= release_date].copy()

    launch_window = post_release[
        (post_release["post_date"] >= release_date)
        & (post_release["post_date"] < launch_end)
    ]

    launch_approval = approval_rate(launch_window)

    if len(post_release) < min_reviews:
        return {
            "has_review_file": True,
            "launch_approval_90d": launch_approval,
            "launch_reviews_90d": len(launch_window),
            "qualified_approval_90d": None,
            "qualified_reviews_90d": 0,
            "discovery_lag_days": None,
            "reached_qualified_threshold": False,
        }

    discovery_date = post_release.iloc[min_reviews - 1]["post_date"].normalize()
    qualified_end = discovery_date + timedelta(days=window_days)

    qualified_window = post_release[
        (post_release["post_date"] >= discovery_date)
        & (post_release["post_date"] < qualified_end)
    ]

    qualified_approval = approval_rate(qualified_window)
    discovery_lag_days = int((discovery_date - release_date).days)

    return {
        "has_review_file": True,
        "launch_approval_90d": launch_approval,
        "launch_reviews_90d": len(launch_window),
        "qualified_approval_90d": qualified_approval,
        "qualified_reviews_90d": len(qualified_window),
        "discovery_lag_days": discovery_lag_days,
        "reached_qualified_threshold": True,
    }


games = load_games(GAMES_PATH)
review_lookup = build_review_file_lookup(REVIEWS_DIR)

window_rows = []

for i, row in games.iterrows():
    appid = int(row["appid"])
    review_path = review_lookup.get(appid)

    metrics = compute_reception_windows(
        review_path=review_path,
        release_date=row["release_date"],
    )

    metrics["appid"] = appid
    window_rows.append(metrics)

    if (i + 1) % 500 == 0:
        print(f"Processed {i + 1:,} games")


windows = pd.DataFrame(window_rows)

games_with_windows = games.merge(
    windows,
    on="appid",
    how="left",
)

games_with_windows["approval_gap_qualified_minus_launch"] = (
    games_with_windows["qualified_approval_90d"]
    - games_with_windows["launch_approval_90d"]
)

games_with_windows.to_csv(OUT_PATH, index=False)

print(f"Saved: {OUT_PATH}")
print(games_with_windows[
    [
        "appid",
        "name",
        "release_date",
        "launch_approval_90d",
        "launch_reviews_90d",
        "qualified_approval_90d",
        "qualified_reviews_90d",
        "discovery_lag_days",
    ]
].head())


# Optional quick diagnostic plot
plot_df = games_with_windows.dropna(
    subset=["launch_approval_90d", "qualified_approval_90d"]
).copy()

sns.set_theme(style="whitegrid", context="notebook")

plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=plot_df,
    x="launch_approval_90d",
    y="qualified_approval_90d",
    size="qualified_reviews_90d",
    alpha=0.45,
    legend=False,
)

plt.plot([0, 1], [0, 1], color="black", linewidth=1, linestyle="--")
plt.xlabel("Launch approval, first 90 days")
plt.ylabel("Qualified approval, 90 days after discovery")
plt.title("Launch Reception vs. Post-Discovery Reception")
plt.tight_layout()
plt.show()