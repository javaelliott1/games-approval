# https://data.mendeley.com/datasets/jxy85cr3th/2

import polars as pl
import json
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

with open("data/Mend-2020-2024/games.json", "r", encoding="utf-8") as f:
    data = json.load(f)

rows = []
for appid, info in data.items():
    row = {"appid": int(appid)}
    row.update(info)
    rows.append(row)

games = pd.DataFrame(rows)

#review_sample_hades = pl.read_csv("data/Mend-2020-2024/game Reviews/Game Reviews/1145360_56360.csv")
#review_sample_cyberpunk = pl.read_csv("data/Mend-2020-2024/game Reviews/Game Reviews/1091500_26290.csv")
#review_sample_battle2042 = pl.read_csv("data/Mend-2020-2024/game Reviews/Game Reviews/1517290_66890.csv")
#review_sample_redfall = pl.read_csv("data/Mend-2020-2024/game Reviews/Game Reviews/1294810_4353.csv")
review_sample_eldenring = pl.read_csv("data/Mend-2020-2024/game Reviews/Game Reviews/1245620_13770.csv")
#games[games["name"].str.contains("Elden Ring", case=False, na=False)]
#hades res = games[games['tags'].apply(lambda x: 'Indie' in x)]

res = (
    review_sample_eldenring.with_columns(
    pl.col("post_date")
    .str.strptime(pl.Date, format = "%B %d, %Y")
    )
).with_columns(
    (pl.col("recommend") == "Recommended").cast(pl.Int8)
)


# --- monthly summary ---
monthly = (
    res.with_columns(
        pl.col("post_date").dt.truncate("1mo").alias("month"),
        (pl.col("early_access_review") == "Early Access Review")
        .fill_null(False)
        .alias("is_early_access_review"),
    )
    .group_by("month")
    .agg(
        pl.col("recommend").mean().alias("mean_recommend"),
        pl.len().alias("n_reviews"),
        pl.col("is_early_access_review").sum().alias("n_early_access_reviews"),
    )
    .with_columns(
        (pl.col("n_reviews") - pl.col("n_early_access_reviews")).alias("n_regular_reviews")
    )
    .sort("month")
)

# --- convert for plotting ---
df = monthly.to_pandas()
df["month"] = pd.to_datetime(df["month"])

# --- plot ---
sns.set_theme(style="whitegrid", context="notebook")

fig, ax1 = plt.subplots(figsize=(12, 5))
ax2 = ax1.twinx()

# Bars: regular + early access review volume
bar_width = 24

ax2.bar(
    df["month"],
    df["n_regular_reviews"],
    width=bar_width,
    color="#a8b0ba",
    alpha=0.35,
    label="Regular",
    zorder=1,
)

ax2.bar(
    df["month"],
    df["n_early_access_reviews"],
    bottom=df["n_regular_reviews"],
    width=bar_width,
    color="#e07a2f",
    alpha=0.65,
    label="Early access",
    zorder=1,
)

# Line: recommendation rate
ax1.plot(
    df["month"],
    df["mean_recommend"],
    color="#1f5f99",
    marker="o",
    linewidth=2,
    markersize=4,
    label="Recommend rate",
    zorder=3,
)

# Formatting
ax1.set_title(
    "Monthly Recommendation Rate and Review Volume",
    fontsize=13,
    fontweight="bold",
    pad=10,
)

ax1.set_xlabel("")
ax1.set_ylabel("Recommend rate", fontsize=10)
ax2.set_ylabel("Reviews", fontsize=10)

ax1.yaxis.set_major_formatter(PercentFormatter(1.0))
ax2.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

ax1.tick_params(axis="both", labelsize=9)
ax2.tick_params(axis="y", labelsize=9)

ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))

ax1.set_ylim(
    max(0, df["mean_recommend"].min() - 0.05),
    min(1, df["mean_recommend"].max() + 0.05),
)

# Make line appear above bars
ax1.set_zorder(ax2.get_zorder() + 1)
ax1.patch.set_visible(False)

# Move legend outside the plotting area
line_handles, line_labels = ax1.get_legend_handles_labels()
bar_handles, bar_labels = ax2.get_legend_handles_labels()

fig.legend(
    line_handles + bar_handles,
    line_labels + bar_labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.02),
    ncol=3,
    frameon=False,
    fontsize=9,
)

ax1.grid(True, axis="y", alpha=0.3)
ax1.grid(False, axis="x")
ax2.grid(False)

fig.subplots_adjust(bottom=0.22, right=0.88)
plt.show()




#games.to_csv('data/Mend-2020-2024/games_list.csv')
