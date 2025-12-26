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
from sklearn import model_selection
from IPython.display import display

pd.set_option("display.float_format", lambda x: "%.5f" % x)


# %% Custom functions ----------------------------------------------------------
def _max_range_active_days(active_series, date_series):
    """Calculate max len of consecutive active days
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


# %% Initial steps -------------------------------------------------------------
# Sort to be sure first/last are correct
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["user_id", "date"])

# Some new helper columns
cols_act = [
    "deposit_amount",
    "withdraw_amount",
    "casino_bet_amount",
    "casino_win_amount",
    "sports_bet_amount",
    "sports_win_amount",
]

# Initial preparings
df["all_bet_amount"] = df["casino_bet_amount"] + df["sports_bet_amount"]
df["all_win_amount"] = df["casino_win_amount"] + df["sports_win_amount"]
df["is_active"] = (df[cols_act] > 0).any(axis=1).astype(int)
df["month"] = df["date"].dt.to_period("M")
df.drop(
    columns=["casino_bet_amount", "casino_win_amount", "sports_bet_amount", "sports_win_amount"],
    inplace=True,
)

# Calculate days from previous date # * per user
df["days_btw_deposit"] = df[df["deposit_amount"] > 0].groupby("user_id")["date"].diff().dt.days
df["days_btw_deposit"] = df["days_btw_deposit"].fillna(0).astype(int)
# Calculate absolute first non-zero deposit  and month # * per user
df["deposit_first"] = df.groupby("user_id")["deposit_amount"].transform(
    lambda x: x[x > 0].iloc[0] if (x > 0).any() else 0
)
# Calculate int amount of months since first month # * per user
df["month_first"] = df.groupby("user_id")["month"].transform("min")
df["months_span_count"] = (df["month"] - df["month_first"]).apply(lambda x: x.n)


# %% Calculate totals ----------------------------------------------------------
print("\nCalculating aggregated features...")


# Helper functions for custom aggregations
def _mean_non_zero(x):
    """Calculate mean of non-zero values"""
    non_zero = x[x > 0]
    return non_zero.mean() if len(non_zero) > 0 else 0


def _min_non_zero(x):
    """Calculate min of non-zero values"""
    non_zero = x[x > 0]
    return non_zero.min() if len(non_zero) > 0 else 0


_count_non_zero = lambda x: (x > 0).sum()

# Group by month and ?
df_m = (
    # df.groupby(["month", "brand"])
    df.groupby(["month", "user_id", "brand", "user_affiliate_id"])
    .agg(
        # ^ Aggregations Block -------------------------------------------------
        # * Sums
        deposit_sum=("deposit_amount", "sum"),
        withdraw_sum=("withdraw_amount", "sum"),
        all_bet_sum=("all_bet_amount", "sum"),
        all_win_sum=("all_win_amount", "sum"),
        # * Counts (> 0)
        deposit_count=("deposit_amount", _count_non_zero),
        withdraw_count=("withdraw_amount", _count_non_zero),
        all_bet_count=("all_bet_amount", _count_non_zero),
        all_win_count=("all_win_amount", _count_non_zero),
        # * Averages (> 0)
        deposit_avg=("deposit_amount", _mean_non_zero),
        withdraw_avg=("withdraw_amount", _mean_non_zero),
        all_bet_avg=("all_bet_amount", _mean_non_zero),
        all_win_avg=("all_win_amount", _mean_non_zero),
        # * Min (> 0)
        deposit_min=("deposit_amount", _min_non_zero),
        withdraw_min=("withdraw_amount", _min_non_zero),
        all_bet_min=("all_bet_amount", _min_non_zero),
        all_win_min=("all_win_amount", _min_non_zero),
        # * Max
        deposit_max=("deposit_amount", "max"),
        withdraw_max=("withdraw_amount", "max"),
        all_bet_max=("all_bet_amount", "max"),
        all_win_max=("all_win_amount", "max"),
        # ^ Month Activity Block -----------------------------------------------
        days_active_count=("is_active", "sum"),
        days_active_max_seq=(
            "is_active",
            lambda x: _max_range_active_days(
                x.astype(bool),
                df.loc[x.index, "date"],
            ),
        ),
        days_max_btw_deposit=("days_btw_deposit", "max"),
        # ^ Cumulative \ Rolling block -----------------------------------------
        months_span_count=("months_span_count", "max"),
        deposit_first=("deposit_first", "mean"),
        # Helper columns to be removed later
        days_span_count=("date", lambda x: (x.max() - x.min()).days + 1),
    )
    .reset_index()
)

# Month Activity Block: Frequency columns
df_m["deposit_act_freq"] = df_m["deposit_count"] / 30.4
df_m["withdraw_act_freq"] = df_m["withdraw_count"] / 30.4
df_m["all_bet_act_freq"] = df_m["all_bet_count"] / 30.4
df_m["all_win_act_freq"] = df_m["all_win_count"] / 30.4

# Ratios block
df_m["days_active_ratio"] = df_m["days_active_count"] / 30.4
df_m["deposit_withdraw_ratio"] = (
    (df_m["deposit_sum"] / df_m["withdraw_sum"]).replace(np.inf, 0).fillna(0)
)
df_m["deposit_all_bet_ratio"] = (
    (df_m["deposit_sum"] / df_m["all_bet_sum"]).replace(np.inf, 0).fillna(0)
)
df_m["deposit_all_win_ratio"] = (
    (df_m["deposit_sum"] / df_m["all_win_sum"]).replace(np.inf, 0).fillna(0)
)
df_m["deposit_income_ratio"] = (
    (df_m["deposit_sum"] / (df_m["all_bet_sum"] - df_m["all_win_sum"])).replace(np.inf, 0).fillna(0)
)
df_m["all_bet_win_ratio"] = (df_m["all_bet_sum"] / df_m["all_win_sum"]).replace(np.inf, 0).fillna(0)
df_m["deposit_withdraw_diff"] = df_m["deposit_sum"] - df_m["withdraw_sum"]
df_m["all_bet_win_diff"] = df_m["all_bet_sum"] - df_m["all_win_sum"]

# Cumulative month block
df_m["deposit_sum_first_month"] = df_m.groupby("user_id")["deposit_sum"].transform("first")


# %% Split processed data ------------------------------------------------------
print(f"\nSplit players on dev & test sets.")
df_train, df_test = model_selection.train_test_split(
    df_m,
    train_size=0.85,
    random_state=42,
    shuffle=True,
    stratify=df_m["brand"],
)
print(f"Split dev set on train & validation sets.")
df_train, df_val = model_selection.train_test_split(
    df_train,
    train_size=0.85,
    random_state=42,
    shuffle=True,
    stratify=df_train["brand"],
)

print(f"\nOrigin set contains: {df_m.shape[0]} players")
print(f"\tTrain set contains: {df_train.shape[0]} unique players.")
print(f"\tValidation set contains: {df_val.shape[0]} unique players.")
print(f"\tTest set contains: {df_test.shape[0]}  unique players.")


# %% Get and save train, validation and test datasets --------------------------
path_to_save = PROJECT_DATA_DIR_PATH

print(f"Save train, validation and test datasets to {path_to_save} ...", end=" ")
print(f"\nTrain set contains: {df_train.shape[0]:,} rows and {df_train.shape[1]} cols.")
print(f"Val set contains: {df_val.shape[0]:,} rows and {df_val.shape[1]} cols.")
print(f"Test set contains: {df_test.shape[0]:,} rows and {df_test.shape[1]} cols.")

df_train.to_csv(
    path_to_save / "players_train.csv",
    index=False,
    encoding="utf-8-sig",
)
df_val.to_csv(
    path_to_save / "players_val.csv",
    index=False,
    encoding="utf-8-sig",
)
df_test.to_csv(
    path_to_save / "players_test.csv",
    index=False,
    encoding="utf-8-sig",
)
print("Done.")


# %% Some manual inspections ---------------------------------------------------
# display(df_m.info(verbose=True, show_counts=True, memory_usage=True))

# df_m[
#     (df_m["days_since_last_deposit"] != df_m["days_since_last_activity"])
#     & (df_m["sports_bet_amount_sum"] > 0)
# ].sample(20).T

# user_ids = [291489, 245481, 236255, 970202, 298671, 660993, 802568]
# df_m[df_m["user_id"].isin(user_ids)].T


# df[df["user_id"] == 291489]

# df[
#     (df["user_id"] == 291489)
#     & (
#         (df["month"] == "2022-01")
#         | (df["month"] == "2022-02")
#         | (df["month"] == "2022-03")
#         | (df["month"] == "2022-04")
#         | (df["month"] == "2022-05")
#     )
# ]

# df_m[df_m["user_id"] == 291489].T

# Get dictionary of dtypes as read in by Pandas read_csv()
# dict(zip(list(df_m),[df_m[x].dtype.name for x in df_m]))
