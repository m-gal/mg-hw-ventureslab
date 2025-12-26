"""
@author: mikhail.galkin
"""

# %% Setup ---------------------------------------------------------------------
import sys
from pathlib import Path

sys.path.extend([".", "./.", "././.", "..", "../..", "../../..", "src"])
PROJECT_ROOT_DIR_NAME = "mg-hw-ventureslab"

try:
    id = list(Path.cwd().parts).index(PROJECT_ROOT_DIR_NAME)
    PROJECT_DIR_PATH = Path(*Path.cwd().parts[: id + 1])
except ValueError:
    print(f"Project folder '{PROJECT_ROOT_DIR_NAME}' could not found in the path. See 'config.py'.")

print(f"\nRoot project folder path is: {PROJECT_DIR_PATH}")

PROJECT_DATA_DIR_PATH = PROJECT_DIR_PATH / "data"
PROJECT_REPORTS_DIR_PATH = PROJECT_DIR_PATH / "reports"
PROJECT_MODELS_DIR_PATH = PROJECT_DIR_PATH / "models"
PROJECT_TRACKING_DIR_PATH = PROJECT_DIR_PATH / "tracks"


# %% Load libs -----------------------------------------------------------------
import pandas as pd
import numpy as np
from pathlib import Path
from IPython.display import display
from ydata_profiling import ProfileReport

pd.set_option("display.float_format", lambda x: "%.5f" % x)


# %% Custom functions ----------------------------------------------------------
def _max_range_active_days(active_series, date_series):
    """Calculate mal len of consecutive active days
    Args:
        active_series (bool): series sorted by date
        date_series (datetime): corresponding sorted dates
    """

    # Only keep active days
    active_dates = date_series[active_series].reset_index(drop=True)
    if active_dates.empty:
        return 0

    # Calc gaps between consecutive active days
    gaps = active_dates.diff().dt.days.fillna(1)

    # Consecutive days counter
    range = (gaps != 1).cumsum()
    return range.value_counts().max()


# %% Read the cleaned data -----------------------------------------------------
data_path = PROJECT_DATA_DIR_PATH / "data_cleaned.csv"
df = pd.read_csv(
    data_path,
    parse_dates=["date"],
    date_format={"date": "%Y-%m-%d"},
)
display(df.info(verbose=True, show_counts=True, memory_usage=True))
print("Done.")


# %% Calculate totals ----------------------------------------------------------
print("\nCalculating aggregated features...")
# Sort to be sure first/last are correct
df = df.sort_values(["user_id", "date"])

# Some new helper columns
cols = [
    "deposit_amount",
    "withdraw_amount",
    "casino_bet_amount",
    "casino_win_amount",
    "sports_bet_amount",
    "sports_win_amount",
]
# Active day's flag & bet\win ratios
df["is_active"] = (df[cols] > 0).any(axis=1).astype(int)
df["casino_bet_win_ratio"] = df["casino_bet_amount"] / df["casino_win_amount"].replace(0, 1)
df["sports_bet_win_ratio"] = df["sports_bet_amount"] / df["sports_win_amount"].replace(0, 1)


# Helpers for calculating cases only > 0
amount_count = lambda x: (x > 0).sum()
amount_avg = lambda x: x[x > 0].mean() if (x > 0).sum() > 0 else 0


# Aggregating
CURRENT_DATE = pd.to_datetime("2024-06-01")
df_agg = (
    df.groupby(["user_id", "brand", "user_affiliate_id"])
    .agg(
        # # dates & activity
        # date_first=("date", "first"),
        # date_last=("date", "last"),
        days_span_count=("date", lambda x: (x.max() - x.min()).days + 1),
        days_active_count=("is_active", "sum"),
        days_active_max_seq=(
            "is_active",
            lambda x: _max_range_active_days(x.astype(bool), df.loc[x.index, "date"]),
        ),
        # deposit stuff
        deposit_amount_first=("deposit_amount", "first"),
        deposit_amount_last=("deposit_amount", "last"),
        deposit_amount_max=("deposit_amount", "max"),
        # sums
        deposit_amount_sum=("deposit_amount", "sum"),
        withdraw_amount_sum=("withdraw_amount", "sum"),
        casino_bet_amount_sum=("casino_bet_amount", "sum"),
        casino_win_amount_sum=("casino_win_amount", "sum"),
        sports_bet_amount_sum=("sports_bet_amount", "sum"),
        sports_win_amount_sum=("sports_win_amount", "sum"),
        # counts (> 0)
        deposit_count=("deposit_amount", amount_count),
        withdraw_count=("withdraw_amount", amount_count),
        casino_bet_count=("casino_bet_amount", amount_count),
        casino_win_count=("casino_win_amount", amount_count),
        sports_bet_count=("sports_bet_amount", amount_count),
        sports_win_count=("sports_win_amount", amount_count),
        # averages (> 0)
        deposit_amount_avg=("deposit_amount", amount_avg),
        withdraw_amount_avg=("withdraw_amount", amount_avg),
        casino_bet_amount_avg=("casino_bet_amount", amount_avg),
        casino_win_amount_avg=("casino_win_amount", amount_avg),
        sports_bet_amount_avg=("sports_bet_amount", amount_avg),
        sports_win_amount_avg=("sports_win_amount", amount_avg),
        # ratios
        casino_bet_win_ratio_avg=("casino_bet_win_ratio", "mean"),
        sports_bet_win_ratio_avg=("sports_bet_win_ratio", "mean"),
    )
    .reset_index()
)

# Duration & activity (in days)
days_active_ratio = df_agg["days_active_count"] / df_agg["days_span_count"]
last_active = df[df["is_active"] == 1].groupby(["user_id"])["date"].max()
last_deposit = df[df["deposit_amount"] > 0].groupby(["user_id"])["date"].max()
# Merge
df_agg = df_agg.merge(last_deposit.rename("last_deposit_date"), on=["user_id"], how="left")
df_agg = df_agg.merge(last_active.rename("last_active_date"), on=["user_id"], how="left")
# Insert
df_agg.insert(8, "days_active_ratio", days_active_ratio)
df_agg.insert(9, "days_since_last_activity", (CURRENT_DATE - df_agg["last_active_date"]).dt.days)
df_agg.insert(9, "days_since_last_deposit", (CURRENT_DATE - df_agg["last_deposit_date"]).dt.days)
# Treat nulls
df_agg["days_since_last_activity"] = df_agg["days_since_last_activity"].fillna(0)
df_agg["days_since_last_deposit"] = df_agg["days_since_last_deposit"].fillna(0)
# Drop helper columns
df_agg = df_agg.drop(columns=["last_active_date", "last_deposit_date"])

# Total bet amount (casino + sports)
total_bet_amount_sum = df_agg["casino_bet_amount_sum"] + df_agg["sports_bet_amount_sum"]
df_agg.insert(14, "total_bet_amount_sum", total_bet_amount_sum)

# Bet\Win total ratios
df_agg["casino_bet_win_ratio"] = df_agg["casino_bet_amount_sum"] / df_agg[
    "casino_win_amount_sum"
].replace(0, 1)

df_agg["sports_bet_win_ratio"] = df_agg["sports_bet_amount_sum"] / df_agg[
    "sports_win_amount_sum"
].replace(0, 1)

df_agg["total_bet_win_ratio"] = (
    df_agg["casino_bet_amount_sum"] + df_agg["sports_bet_amount_sum"]
) / (df_agg["casino_win_amount_sum"] + df_agg["sports_win_amount_sum"]).replace(0, 1)

df_agg["total_deposit_withdraw_ratio"] = df_agg["deposit_amount_sum"] / df_agg[
    "withdraw_amount_sum"
].replace(0, 1)

df_agg["casino_prefer_ratio"] = df_agg["casino_bet_amount_sum"] / (
    df_agg["casino_bet_amount_sum"] + df_agg["sports_bet_amount_sum"]
).replace(0, 1)

# Frequency
df_agg["deposit_act_freq"] = df_agg["deposit_count"] / df_agg["days_span_count"].replace(0, 1)
df_agg["withdraw_act_freq"] = df_agg["withdraw_count"] / df_agg["days_span_count"].replace(0, 1)
df_agg["casino_bet_act_freq"] = df_agg["casino_bet_count"] / df_agg["days_span_count"].replace(0, 1)
df_agg["sports_bet_act_freq"] = df_agg["sports_bet_count"] / df_agg["days_span_count"].replace(0, 1)
df_agg["total_bet_act_freq"] = (df_agg["casino_bet_count"] + df_agg["sports_bet_count"]) / df_agg[
    "days_span_count"
].replace(0, 1)

# Profitability
df_agg["net_deposit_withdraw"] = df_agg["deposit_amount_sum"] - df_agg["withdraw_amount_sum"]

df_agg["net_bet_win_revenue"] = (
    df_agg["casino_bet_amount_sum"] + df_agg["sports_bet_amount_sum"]
) - (df_agg["casino_win_amount_sum"] + df_agg["sports_win_amount_sum"])

df_agg["net_revenue_deposit_ratio"] = df_agg["net_bet_win_revenue"] / df_agg[
    "deposit_amount_sum"
].replace(0, 1)
print("Done.")


# %% Save prepared data --------------------------------------------------------
data_prepared_path = PROJECT_DATA_DIR_PATH / "data_prepared_cluster.csv"
df_agg.to_csv(data_prepared_path, index=False)
print(f"Prepared data saved to: {data_prepared_path}")
print("Done.")


# %% EDA with pandas_profiling package -----------------------------------------
# Get a data profile with ordinary report
profile = ProfileReport(df_agg, title="Prepared Data EDA Report")
profile.to_file(PROJECT_REPORTS_DIR_PATH / "eda_report_prepared.html")
print("Done.")


# %% Some manual inspections ---------------------------------------------------
# display(df_agg.info(verbose=True, show_counts=True, memory_usage=True))

# df_agg[
#     (df_agg["days_since_last_deposit"] != df_agg["days_since_last_activity"])
#     & (df_agg["sports_bet_amount_sum"] > 0)
# ].sample(20).T

# user_ids = [291489, 245481, 236255, 970202, 298671, 660993, 802568]
# df_agg[df_agg["user_id"].isin(user_ids)].T
