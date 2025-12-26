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
from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from IPython.display import display

pd.set_option("display.float_format", lambda x: "%.5f" % x)


# %% Custom functions ----------------------------------------------------------


# %% Read the cleaned data -----------------------------------------------------
data_path = PROJECT_DATA_DIR_PATH / "data_prepared_cluster.csv"
use_cols = [
    "user_id",
    "days_active_ratio",
    "days_since_last_activity",
    "deposit_act_freq",
    "total_bet_act_freq",
    "deposit_amount_sum",
    "withdraw_amount_sum",
    "total_bet_amount_sum",
    "net_deposit_withdraw",
    "net_bet_win_revenue",
    "days_span_count",
    "deposit_amount_avg",
    "casino_prefer_ratio",
    "total_bet_win_ratio",
    "net_revenue_deposit_ratio",
]
df = pd.read_csv(
    data_path,
    # usecols=use_cols,
)
display(df.info(verbose=True, show_counts=True, memory_usage=True))
print("Done.")


# %% Data preparing ------------------------------------------------------------
feature_cols = [x for x in use_cols if x != "user_id"]
feature_cols = [
    "days_active_ratio",
    "days_since_last_activity",
    "deposit_act_freq",
    "total_bet_act_freq",
    "deposit_amount_sum",
    "withdraw_amount_sum",
    "total_bet_amount_sum",
    "net_deposit_withdraw",
    "net_bet_win_revenue",
    "days_span_count",
    "deposit_amount_avg",
    "casino_prefer_ratio",
    "total_bet_win_ratio",
    "net_revenue_deposit_ratio",
]
X = df[feature_cols].copy()

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# %% Find optimal K with Elbow -------------------------------------------------
wcss = []  # Inertia (Within-Cluster Sum of Squares)
silhouette = []
K_range = range(2, 11)

print("Calculate metrics for different cluster numbers...")
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)
    silhouette.append(silhouette_score(X_scaled, kmeans.labels_))
    print(f"K={k}: Inertia={kmeans.inertia_:.2f}, Silhouette={silhouette[-1]:.3f}")

# Elbow vs wcss
plt.figure(figsize=(10, 5))
plt.plot(K_range, wcss, marker="o", linestyle="--", color="red")
plt.title("Elbow via Within-Cluster Sum of Squares")
plt.xlabel("# Clusters")
plt.ylabel("WCSS")
plt.show()

# Elbow vs silhouette
plt.figure(figsize=(10, 5))
plt.plot(K_range, silhouette, marker="o", linestyle="--", color="blue")
plt.title("Elbow via Silhouette score")
plt.xlabel("# Clusters")
plt.ylabel("Silhouette Score")
plt.show()


# %% K-Means -------------------------------------------------------------------
print(f"\nDoing K-Means algorithm ...")
optimal_k = 4
print(f"with K={optimal_k} clusters...")

# K-Means with K
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=14)
df["cluster_kmeans"] = kmeans.fit_predict(X_scaled)

# Cluster analysis
print("Clusters' mean values:")
cluster_means = df.groupby("cluster_kmeans")[feature_cols].mean().reset_index()
display(cluster_means)
# Cluster profiles
print("\nCluster profiles (normalized):")
cluster_norm = (cluster_means - cluster_means.mean()) / cluster_means.std()
display(cluster_norm.round(3))

# Create the pie chart
clusters = df["cluster_kmeans"].value_counts().sort_index()
labels = [
    f"Cluster {lab}\n{size} players"
    for lab, size in zip(clusters.index.astype(str), clusters.values)
]
plt.figure(figsize=(12, 8))
wedges, texts, autotexts = plt.pie(
    clusters.values,
    labels=labels,
    colors=plt.cm.Accent(np.linspace(0, 1, len(clusters))),
    autopct="%1.2f%%",
    textprops={"fontsize": 12},
    startangle=45,
    explode=(0.01, 0.01, 0.01, 0.1),
)
plt.title("Players Segmentation - Cluster Distribution", pad=20)
plt.axis("equal")
plt.tight_layout()
plt.show()


# %% Visualization: PCA 2D -----------------------------------------------------
print("Creating PCA visualization (Fast and Interpretable)...")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# Explained variance
explained_var = pca.explained_variance_ratio_
print(f"PCA Explained Variance: PC1={explained_var[0]:.2%}, PC2={explained_var[1]:.2%}")

plt.figure(figsize=(12, 8))
scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=df["cluster_kmeans"],
    cmap="Accent",
    s=100,
    alpha=0.6,
    edgecolors="w",
    linewidth=0.5,
)
plt.xlabel(f"First Principal Component ({explained_var[0]:.1%} variance)")
plt.ylabel(f"Second Principal Component ({explained_var[1]:.1%} variance)")
plt.title("Players Segments - PCA Visualization")
plt.colorbar(scatter, label="Cluster")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# %% Visualization: t-SNE -----------------------------------------------------
print("Creating t-SNE visualization (Better for complex patterns)...")
print("... this may take a while ...")
tsne = TSNE(
    n_components=2,
    random_state=42,
    perplexity=25,
    n_iter=1000,
)
X_tsne = tsne.fit_transform(X_scaled)

plt.figure(figsize=(12, 8))
scatter = plt.scatter(
    X_tsne[:, 0],
    X_tsne[:, 1],
    c=df["cluster_kmeans"],
    cmap="Accent",
    s=100,
    alpha=0.6,
    edgecolors="w",
    linewidth=0.5,
)
plt.xlabel("t-SNE Component 1")
plt.ylabel("t-SNE Component 2")
plt.title("Players Segments - t-SNE Visualization")
plt.colorbar(scatter, label="Cluster")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# %% Visualization: Cluster Characteristics Heatmap ----------------------------
print("Creating cluster characteristics heatmap...")
cluster_means = df.groupby("cluster_kmeans")[feature_cols].mean()
cluster_normalized = (cluster_means - cluster_means.min()) / (
    cluster_means.max() - cluster_means.min()
)

plt.figure(figsize=(14, 8))
sns.heatmap(
    cluster_normalized.T,
    annot=False,
    cmap="RdYlGn",
    cbar_kws={"label": "Normalized Value"},
    linewidths=0.5,
)
plt.title("Clusters Characteristics Heatmap (Normalized)")
plt.xlabel("Cluster", fontsize=12)
plt.ylabel("Features", fontsize=12)
plt.tight_layout()
plt.show()


# %% Visualization: Radar Chart for Each Cluster -------------------------------
print("Creating radar charts...")
# Select key metrics
radar_features = [
    "deposit_amount_sum",
    "total_bet_amount_sum",
    "net_deposit_withdraw",
    "net_bet_win_revenue",
    "days_since_last_activity",
    "days_active_ratio",
    "deposit_act_freq",
    "total_bet_act_freq",
    "total_bet_win_ratio",
    "net_revenue_deposit_ratio",
    "casino_prefer_ratio",
]

cluster_radar = df.groupby("cluster_kmeans")[radar_features].mean()
cluster_radar_norm = (cluster_radar - cluster_radar.min()) / (
    cluster_radar.max() - cluster_radar.min()
)

n_clusters = len(cluster_radar)
fig, axes = plt.subplots(
    n_clusters // 2,
    2,
    figsize=(14, 14),
    subplot_kw=dict(projection="polar"),
)

axes = axes.flatten()  # for easy iteration
for idx, cluster_id in enumerate(cluster_radar_norm.index):
    ax = axes[idx]
    values = cluster_radar_norm.loc[cluster_id].values.tolist()
    values += values[:1]  # Complete the circle
    angles = np.linspace(0, 2 * np.pi, len(radar_features), endpoint=False).tolist()
    angles += angles[:1]
    ax.plot(angles, values, "o-", linewidth=2, label=f"Cluster {cluster_id}")
    ax.fill(angles, values, alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f.replace("_", "\n") for f in radar_features], size=10)
    ax.set_ylim(0, 1)
    ax.set_title(f"Cluster {cluster_id}", size=14, fontweight="bold", pad=20)
    ax.grid(True)

plt.tight_layout()
# Add "Radars" text in the center with red color
fig.text(
    0.5,
    0.47,
    "Ventures Lab\nRadars",
    fontsize=40,
    color="red",
    alpha=0.3,
    ha="center",
    va="center",
    fontweight="bold",
    rotation=0,
)
plt.show()


# %% Visualization: Cluster Size and Key Metrics Dashboard ---------------------
print("Creating dashboard...")
fig, axes = plt.subplots(4, 3, figsize=(18, 20))

# Cluster sizes
cluster_sizes = df["cluster_kmeans"].value_counts().sort_index()
axes[0, 0].bar(
    cluster_sizes.index,
    cluster_sizes.values,
    color=plt.cm.Accent(np.linspace(0, 1, len(cluster_sizes))),
)
axes[0, 0].set_xlabel("Cluster")
axes[0, 0].set_ylabel("Number of Users")
axes[0, 0].set_title("Clusters Size Distribution")
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].xaxis.set_major_locator(MaxNLocator(integer=True))

# Key metrics by cluster
metrics_to_plot = [
    ("deposit_amount_sum", "Total Deposits"),
    ("total_bet_amount_sum", "Total Bets"),
    ("net_deposit_withdraw", "(Total Deposit - Total Withdraw)"),
    ("net_bet_win_revenue", "Revenue: (Total Bets - Total Wins)"),
    ("days_since_last_activity", "Days Since Last Activity"),
    ("days_active_ratio", "Active Days Ratio"),
    ("deposit_act_freq", "Deposit Frequency"),
    ("total_bet_act_freq", "Betting Frequency"),
    ("total_bet_win_ratio", "Total Bets / Total Wins Ratio"),
    ("net_revenue_deposit_ratio", "Total Revenue / Total Deposit Ratio"),
    ("casino_prefer_ratio", "Casino Preference Ratio"),
]

for idx, (metric, title) in enumerate(metrics_to_plot):
    row = (idx + 1) // 3
    col = (idx + 1) % 3
    cluster_metric = df.groupby("cluster_kmeans")[metric].mean()
    axes[row, col].bar(
        cluster_metric.index,
        cluster_metric.values,
        color=plt.cm.Accent(np.linspace(0, 1, len(cluster_metric))),
    )
    axes[row, col].set_xlabel("Cluster")
    axes[row, col].set_ylabel("Mean Value")
    axes[row, col].set_title(f"{title} by Cluster")
    axes[row, col].grid(True, alpha=0.3)
    axes[row, col].tick_params(axis="x", rotation=0)
    axes[row, col].xaxis.set_major_locator(MaxNLocator(integer=True))
    # axes[row, col].ticklabel_format(axis="y", style='plain')

plt.tight_layout()
plt.show()

print("\nVisualization complete!")
print(f"Total players: {len(df)}")
print(f"Number of clusters: {df['cluster_kmeans'].nunique()}")
print("Done.")


# %% Save clustered data --------------------------------------------------------
data_segments_path = PROJECT_DATA_DIR_PATH / "data_prepared_clustered.csv"
df.to_csv(data_segments_path, index=False)
print(f"User segments data saved to: {data_segments_path}")
print("Done.")


# %% Some manual inspections ---------------------------------------------------
# user_ids = [291489, 245481, 236255, 970202, 298671, 660993, 802568]
# df[df["user_id"].isin(user_ids)].T
