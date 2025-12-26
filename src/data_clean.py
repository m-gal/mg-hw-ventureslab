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
from IPython.display import display

from ydata_profiling import ProfileReport


# %% Custom functions ----------------------------------------------------------
def _df_get_glimpse(df, n_rows=4):
    """Returns a glimpse for related DF"""
    # Get first info about data set
    print(f"\nGET GLIMPSE: ---------------------------------------------------")
    print(f"Count of duplicated rows : {df.duplicated().sum()}")
    print(f"\n----DF: Information about:")
    display(df.info(verbose=True, show_counts=True, memory_usage=True))
    # Get NA's info
    print(f"\n----DF: %Missing data:")
    print(f"n#NA = {df.isna().sum().sum()}\n%NA = {df.isna().sum().sum()/df.size*100}")
    df_na = pd.concat(
        [df.isna().sum(), df.isna().sum() / len(df) * 100, df.notna().sum()],
        axis=1,
        keys=["# NA", "% NA", "# ~NA"],
    ).sort_values("% NA")
    display(df_na)
    print(f"\n----DF: Descriptive statistics:")
    display(df.describe(include="all", percentiles=[0.25, 0.5, 0.75, 0.99]).round(3).T)
    if n_rows is not None:
        print(f"\n----DF: Random {n_rows} rows:")
        display(df.sample(n=n_rows).T)


def _outliers_get_zscores(df, cols_to_check=None, sigma=3):
    print(f"\nGet columns' outliers with {sigma}-sigma Z-score...")
    if cols_to_check is None:
        cols_to_check = df.select_dtypes(include=["float64", "int64"]).columns.tolist()
    else:
        cols_to_check = cols_to_check

    cols = []
    nums = []
    df_out = None
    for col in cols_to_check:
        mean = df[col].mean(skipna=True)
        std = df[col].std(skipna=True)
        z = np.abs(df[col] - mean) > (sigma * std)
        num_outs = z.sum()

        if num_outs > 0:
            prcnt = num_outs / df[col].count() * 100
            print(f"\t{col}: \t{num_outs} outliers - {prcnt:.4f}% of non-NA values.")
            # display(df.loc[z, col])
            cols.append(col)
            nums.append(num_outs)
            df_out = pd.concat([df_out, z], axis=1)
    # display(df_out.sum())
    return df_out


# %% Read the data & get first glimpse -----------------------------------------
data_path = PROJECT_DATA_DIR_PATH / "data.csv"
# date_parser = lambda x: pd.to_datetime(x, format="%d/%m/%Y").date()
df = pd.read_csv(
    data_path,
    parse_dates=["date"],
    date_format={"date": "%d/%m/%Y"},
    dayfirst=True,
)
_df_get_glimpse(df, n_rows=8)
print("Done.")


# %% Detect outliers with Z-score method ---------------------------------------
cols_numeric = df.select_dtypes(include=["number"]).columns.tolist()
cols_to_drop = ["user_id", "new_registration", "first_time_deposit"]
cols_to_check = [x for x in cols_numeric if x not in cols_to_drop]

df_out = _outliers_get_zscores(df, cols_to_check=cols_to_check, sigma=3)


# %% Treat the data quality issues ---------------------------------------------
# Check 'brand' column: numeric values
mask_brand = df["brand"].str.contains(r"\d", na=False)
print(f"'brand': # rows with numeric values: {sum(mask_brand)}")
if sum(mask_brand) > 0:
    display(df[mask_brand].head())
    df.loc[mask_brand, "brand"] = np.nan  # set to NaN

# Check 'user_affiliate_id': non-numeric values
mask_user_affiliate_id = df["user_affiliate_id"].str.contains("[a-zA-Z]", na=False)
print(f"\n'user_affiliate_id': # rows with non-numeric values: {sum(mask_user_affiliate_id)}")
if sum(mask_user_affiliate_id) > 0:
    display(df[mask_user_affiliate_id].head())
    df.loc[mask_user_affiliate_id, "user_affiliate_id"] = np.nan  # set to NaN

# Check 'money' columns: negative values
cols_money = [
    "deposit_amount",
    "withdraw_amount",
    "casino_bet_amount",
    "casino_win_amount",
    "sports_bet_amount",
    "sports_win_amount",
]
neg_counts = (df[cols_money] < 0).sum()
print("\n'money' columns: # rows with negative values:")
display(neg_counts)
df[cols_money] = df[cols_money].abs()  # switch to positive

# Check 'money' columns: deposit consistency
cols_amount = [
    "withdraw_amount",
    "casino_bet_amount",
    "casino_win_amount",
    "sports_bet_amount",
    "sports_win_amount",
]
df_filtered = df[(df["deposit_amount"] >= 0) & (df[cols_amount].isnull().any(axis=1))]
print("\n'money amount' columns: # NA rows with 'deposit_amount' >= 0:")
display(df_filtered[cols_amount].isnull().sum())
df[cols_amount] = df[cols_amount].fillna(0)

# Check missing 'user_affiliate_id' values
df["user_affiliate_id"] = df["user_affiliate_id"].fillna("[unk]")

# Check 'user_affiliate_id' & 'brand' consistency per 'user_id'
df_ = df.groupby("user_id")[["user_affiliate_id", "brand"]].nunique().reset_index()
display(df_[(df_["user_affiliate_id"] > 1) | (df_["brand"] > 1)])
del df_

# Check 'new_registration' & 'first_time_deposit' consistency per 'user_id'
df_ = df.groupby("user_id")[["new_registration", "first_time_deposit"]].sum().reset_index()
display(df_[(df_["first_time_deposit"] > 1) | (df_["first_time_deposit"] > 1)])
del df_

print("Done.")


# %% Save the cleaned & outliers data ------------------------------------------
data_cleaned_path = PROJECT_DATA_DIR_PATH / "data_cleaned.csv"
df.to_csv(data_cleaned_path, index=False)
print(f"Cleaned data saved to: {data_cleaned_path}")

# Save outliers data for further analysis
data_outliers_path = PROJECT_DATA_DIR_PATH / "data_outliers.csv"
df_out.to_csv(data_outliers_path, index=False)
print(f"Outliers data saved to: {data_outliers_path}")


# %% EDA with pandas_profiling package -----------------------------------------
# Get a data profile with ordinary report
profile = ProfileReport(df, title="Cleaned Data EDA Report")
profile.to_file(PROJECT_REPORTS_DIR_PATH / "eda_report_cleaned.html")
print("Done.")
