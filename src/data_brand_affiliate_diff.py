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


# %% Load libs -----------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import kruskal, chi2_contingency
from pathlib import Path
from IPython.display import display

pd.set_option("display.float_format", lambda x: "%.5f" % x)
plt.rcParams["figure.figsize"] = (15, 10)
sns.set_style("whitegrid")


# %% Custom functions ----------------------------------------------------------


# %% Read the cleaned data -----------------------------------------------------
data_path = PROJECT_DATA_DIR_PATH / "data_cleaned.csv"
df = pd.read_csv(
    data_path,
    parse_dates=["date"],
    date_format={"date": "%Y-%m-%d"},
)
# Add & rename
# Some new helper columns
cols = [
    "deposit_amount",
    "withdraw_amount",
    "casino_bet_amount",
    "casino_win_amount",
    "sports_bet_amount",
    "sports_win_amount",
]
df["net_deposit"] = df["deposit_amount"] - df["withdraw_amount"]
df["net_income"] = (df["casino_bet_amount"] + df["sports_bet_amount"]) - (
    df["casino_win_amount"] + df["sports_win_amount"]
)
df["is_active"] = (df[cols] > 0).any(axis=1).astype(int)
df.rename(columns={"user_affiliate_id": "affiliate"}, inplace=True)
display(df.info(verbose=True, show_counts=True, memory_usage=True))
print("Done.")


# %% Brands --------------------------------------------------------------------
print("\nBrand Statistics:")
brand_agg = (
    df.groupby("brand")
    .agg(
        {
            "is_active": "sum",
            "user_id": ["count", "nunique"],
            "deposit_amount": ["sum", "mean"],
            "withdraw_amount": ["sum", "mean"],
            "net_deposit": ["sum", "mean"],
            "net_income": ["sum", "mean"],
        }
    )
    .round(2)
).reset_index()
brand_agg.columns = ["brand"] + ["_".join(col).strip() for col in brand_agg.columns.to_list()[1:]]
brand_agg.rename(columns={"is_active_sum": "transaction_count"}, inplace=True)

brand_agg["deposit_withdraw_ratio"] = (
    brand_agg["deposit_amount_sum"] / brand_agg["withdraw_amount_sum"]
).round(3)
brand_agg["deposit_income_ratio"] = (
    brand_agg["deposit_amount_sum"] / brand_agg["net_income_sum"]
).round(3)
display(brand_agg)


# Statistical test: Kruskal-Wallis test
kw_deposit = [group["deposit_amount"].values for _, group in df.groupby("brand")]
kw_withdraw = [group["withdraw_amount"].values for _, group in df.groupby("brand")]
kw_net_deposit = [group["net_deposit"].values for _, group in df.groupby("brand")]
kw_net_income = [group["net_income"].values for _, group in df.groupby("brand")]

print(f"\nKruskal-Wallis Test for Deposits by Brand:")
h_stat_deposit_b, p_val_deposit_b = kruskal(*kw_deposit)
print(f"H-statistic: {h_stat_deposit_b:.4f}, p-value: {p_val_deposit_b:.8f}")
print(f"Significant difference: {'YES' if p_val_deposit_b < 0.05 else 'NO'}")

print(f"\nKruskal-Wallis Test for Withdrawals by Brand:")
h_stat_withdraw_b, p_val_withdraw_b = kruskal(*kw_withdraw)
print(f"H-statistic: {h_stat_withdraw_b:.4f}, p-value: {p_val_withdraw_b:.8f}")
print(f"Significant difference: {'YES' if p_val_withdraw_b < 0.05 else 'NO'}")

print(f"\nKruskal-Wallis Test for Net Deposit by Brand:")
h_stat_net_deposit_b, p_val_net_deposit_b = kruskal(*kw_net_deposit)
print(f"H-statistic: {h_stat_net_deposit_b:.4f}, p-value: {p_val_net_deposit_b:.8f}")
print(f"Significant difference: {'YES' if p_val_net_deposit_b < 0.05 else 'NO'}")

print(f"\nKruskal-Wallis Test for Net Income by Brand:")
h_stat_net_income_b, p_val_net_income_b = kruskal(*kw_net_income)
print(f"H-statistic: {h_stat_net_income_b:.4f}, p-value: {p_val_net_income_b:.8f}")
print(f"Significant difference: {'YES' if p_val_net_income_b < 0.05 else 'NO'}")


# %% Affiliates ----------------------------------------------------------------
print("\nTop 20 (by Transaction) Affiliates Performance:")
df_top_aff = (
    df.groupby(["affiliate"])[["is_active"]]
    .sum()
    .reset_index()
    .sort_values("is_active", ascending=False)
    .head(20)
)
df_top_aff.rename(columns={"is_active": "transaction_count"}, inplace=True)

df_top_aff_data = df[df["affiliate"].isin(df_top_aff["affiliate"].tolist())]
df_aff_stats = (
    df_top_aff_data.groupby("affiliate")
    .agg(
        {
            "user_id": ["count", "nunique"],
            "deposit_amount": ["sum", "mean"],
            "withdraw_amount": ["sum", "mean"],
            "net_deposit": ["sum", "mean"],
            "net_income": ["sum", "mean"],
        }
    )
    .round(2)
).reset_index()

df_aff_stats.columns = ["affiliate"] + [
    "_".join(col).strip() for col in df_aff_stats.columns.to_list()[1:]
]
df_aff_stats = df_aff_stats.sort_values("net_income_sum", ascending=False)
df_aff_stats = pd.merge(df_top_aff, df_aff_stats, on="affiliate")
display(df_aff_stats)

# Statistical test: Kruskal-Wallis test
kw_deposit_aff = [
    group["deposit_amount"].values for _, group in df_top_aff_data.groupby("affiliate")
]
kw_withdraw_aff = [
    group["withdraw_amount"].values for _, group in df_top_aff_data.groupby("affiliate")
]
kw_net_deposit_aff = [
    group["net_deposit"].values for _, group in df_top_aff_data.groupby("affiliate")
]
kw_net_income_aff = [
    group["net_income"].values for _, group in df_top_aff_data.groupby("affiliate")
]

print(f"\nKruskal-Wallis Test for Deposits by Top 20 Affiliates:")
h_stat_deposit_a, p_val_deposit_a = kruskal(*kw_deposit_aff)
print(f"H-statistic: {h_stat_deposit_a:.4f}, p-value: {p_val_deposit_a:.8f}")
print(f"Significant difference: {'YES' if p_val_deposit_a < 0.05 else 'NO'}")

print(f"\nKruskal-Wallis Test for Withdrawals by Top 20 Affiliates:")
h_stat_withdraw_a, p_val_withdraw_a = kruskal(*kw_withdraw_aff)
print(f"H-statistic: {h_stat_withdraw_a:.4f}, p-value: {p_val_withdraw_a:.8f}")
print(f"Significant difference: {'YES' if p_val_withdraw_a < 0.05 else 'NO'}")

print(f"\nKruskal-Wallis Test for Net Deposit by Top 20 Affiliates:")
h_stat_net_deposit_a, p_val_net_deposit_a = kruskal(*kw_net_deposit_aff)
print(f"H-statistic: {h_stat_net_deposit_a:.4f}, p-value: {p_val_net_deposit_a:.8f}")
print(f"Significant difference: {'YES' if p_val_net_deposit_a < 0.05 else 'NO'}")


print(f"\nKruskal-Wallis Test for Net Income by Top 20 Affiliates:")
h_stat_net_income_a, p_val_net_income_a = kruskal(*kw_net_income_aff)
print(f"H-statistic: {h_stat_net_income_a:.4f}, p-value: {p_val_net_income_a:.8f}")
print(f"Significant difference: {'YES' if p_val_net_income_a < 0.05 else 'NO'}")


# %% Brand X Affiliate ---------------------------------------------------------
# Cross-tabulation
brand_affiliate_counts = pd.crosstab(df["brand"], df["affiliate"])
print(f"\nBrand x Affiliate Matrix Shape: {brand_affiliate_counts.shape}")

# Top affiliates per brand
print("\nTop 5 Affiliates per Brand:")
for brand in df["brand"].unique():
    brand_data = df[df["brand"] == brand]
    top_5 = brand_data["affiliate"].value_counts().head(5)
    print(f"\nBrand: {brand}:")
    print(top_5)


# %% Plots ---------------------------------------------------------------------
fig, axes = plt.subplots(3, 2, figsize=(18, 14))
fig.suptitle("Brands & Affiliates", fontsize=14, fontweight="bold")


# Deposit amounts by brand
ax1 = axes[0, 1]
df.boxplot(column="deposit_amount", by="brand", ax=ax1, showfliers=False)
ax1.set_title("Deposit Amounts by Brand (w/o Outliers)")
ax1.set_xlabel("")
ax1.set_ylabel("Deposit Amount")
plt.sca(ax1)
plt.xticks(rotation=0)

# Withdraw amounts by brand
ax2 = axes[0, 0]
df.boxplot(column="withdraw_amount", by="brand", ax=ax2)
ax2.set_title("Withdraw Amounts by Brand")
ax2.set_xlabel("")
ax2.set_ylabel("Withdraw Amount")
plt.sca(ax2)
plt.xticks(rotation=0)

# Net deposit by brand
ax3 = axes[1, 1]
brand_agg.plot(x="brand", y="net_deposit_sum", kind="bar", ax=ax3, color="steelblue", rot=90)
ax3.set_title("Net Deposit by Brand")
ax3.set_xlabel("")
ax3.set_ylabel("Net Deposit Sum")
ax3.set_xticklabels(ax3.get_xticklabels(), rotation=0)

# Transaction count by brand
ax4 = axes[1, 0]
brand_agg.plot(x="brand", y="transaction_count", kind="bar", ax=ax4, color="coral")
ax4.set_title("Transaction Count by Brand")
ax4.set_xlabel("")
ax4.set_ylabel("Transaction Count")
ax4.set_xticklabels(ax4.get_xticklabels(), rotation=0)


# Top 12 affiliates by transaction count
ax5 = axes[2, 0]
df_aff_stats.plot(x="affiliate", y="transaction_count", kind="barh", ax=ax5, color="mediumpurple")
ax5.set_title("Top 20 Affiliates by Transaction Count")
ax5.set_xlabel("Transaction Count")
ax5.set_ylabel("Affiliate")

# Top 20 affiliates by net income
ax6 = axes[2, 1]
df_aff_stats.plot(x="affiliate", y="net_income_sum", kind="barh", ax=ax6, color="seagreen")
ax6.set_title("Net Income for Top 20 (by Transaction)")
ax6.set_xlabel("Net Income Sum")
ax6.set_ylabel("Affiliate")

plt.tight_layout()
plt.show()
fig.savefig(PROJECT_DIR_PATH / "media/02_brands-affiliates.png")


# %% SUMMARY -------------------------------------------------------------------
print("Key Findings:")

print(
    f"""
BRANDS:
- Number of brands: {len(brand_agg)}
- Statistical significance in Deposits: {'YES' if p_val_deposit_b < 0.05 else 'NO'} (p={p_val_deposit_b:.4f})
- Statistical significance in Withdrawals: {'YES' if p_val_withdraw_b < 0.05 else 'NO'} (p={p_val_withdraw_b:.4f})
- Statistical significance in Net Deposits: {'YES' if p_val_net_deposit_b < 0.05 else 'NO'} (p={p_val_net_deposit_b:.4f})
- Statistical significance in Net Income: {'YES' if p_val_net_income_b < 0.05 else 'NO'} (p={p_val_net_income_b:.4f})
- Most profitable brand: {brand_agg.loc[brand_agg['net_income_sum'].idxmax(), "brand"]}
- Highest income ratio brand: {brand_agg.loc[brand_agg['deposit_income_ratio'].idxmax(), "brand"]} - {brand_agg['deposit_income_ratio'].max():.2f}%
"""
)


idx_trans_max = df_aff_stats[df_aff_stats["affiliate"] != "[unk]"]["transaction_count"].idxmax()
idx_income_max = df_aff_stats[df_aff_stats["affiliate"] != "[unk]"]["net_income_mean"].idxmax()
print(
    f"""
AFFILIATES:
- Number of affiliates: {df['affiliate'].nunique()}
- Top affiliate by Transactions: {df_aff_stats.loc[idx_trans_max, "affiliate"]} ({df_aff_stats.loc[idx_trans_max, "transaction_count"]} transactions)
- Top affiliate by Mean Net Income: {df_aff_stats.loc[idx_income_max, "affiliate"]} ( {df_aff_stats.loc[idx_income_max, "net_income_mean"]})
- Affiliate concentration:
    Top 20 affiliates account for {(df_aff_stats["transaction_count"].sum() / df["is_active"].sum() * 100):.1f}% of transactions
    and {(df_aff_stats["net_income_sum"].sum() / df["net_income"].sum() * 100):.1f}% of income.
"""
)
