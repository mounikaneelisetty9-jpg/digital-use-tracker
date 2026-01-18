import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# -----------------------------
# Load data
# -----------------------------
def load_data(file_path):
    if file_path.endswith(".csv"):
        return pd.read_csv(file_path)
    elif file_path.endswith(".json"):
        return pd.read_json(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")

def load_all_data(data_dir="data/raw"):
    files = [os.path.join(data_dir, f) for f in os.listdir(data_dir)]
    dfs = [load_data(f) for f in files]
    return pd.concat(dfs, ignore_index=True)

df = load_all_data()
print(f"Loaded {len(df)} rows")

# -----------------------------
# Clean columns
# -----------------------------
df.columns = [c.lower().strip() for c in df.columns]

# Fix common typo
if "aapp_name" in df.columns:
    df.rename(columns={"aapp_name": "app_name"}, inplace=True)

print("Columns:", df.columns.tolist())

# -----------------------------
# Parse timestamps
# -----------------------------
df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
df["end_time"] = pd.to_datetime(df["end_time"], errors="coerce")

df = df.dropna(subset=["app_name", "start_time", "end_time"])

# -----------------------------
# Feature engineering
# -----------------------------
df["duration_min"] = (df["end_time"] - df["start_time"]).dt.total_seconds() / 60
df["date"] = df["start_time"].dt.date
df["hour"] = df["start_time"].dt.hour

# -----------------------------
# App → category mapping
# -----------------------------
app_category_map = {
    "youtube": "Leisure",
    "tiktok": "Leisure",
    "netflix": "Leisure",
    "chrome": "Work",
    "vscode": "Deep Work",
    "slack": "Work",
}

df["category"] = (
    df["app_name"]
    .str.lower()
    .map(app_category_map)
    .fillna("Other")
)

# -----------------------------
# Aggregations
# -----------------------------
daily_screen_time = (
    df.groupby("date")["duration_min"]
    .sum()
    .reset_index()
)

category_usage = (
    df.groupby("category")["duration_min"]
    .sum()
    .reset_index()
)

hourly_activity = (
    df.groupby("hour")["duration_min"]
    .sum()
    .reset_index()
)

# -----------------------------
# Plot settings
# -----------------------------
sns.set(style="whitegrid")

# -----------------------------
# Plot 1: Daily screen time + trend
# -----------------------------
plt.figure(figsize=(10, 5))

sns.lineplot(
    data=daily_screen_time,
    x="date",
    y="duration_min",
    marker="o",
    label="Daily Total"
)

# Trend line
x = np.arange(len(daily_screen_time))
y = daily_screen_time["duration_min"].values
trend = np.poly1d(np.polyfit(x, y, 1))

plt.plot(
    daily_screen_time["date"],
    trend(x),
    linestyle="--",
    label="Trend"
)

plt.title("Daily Screen Time (minutes)")
plt.xlabel("Date")
plt.ylabel("Minutes")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Plot 2: Category usage
# -----------------------------
plt.figure(figsize=(8, 5))
sns.barplot(data=category_usage, x="category", y="duration_min")
plt.title("Screen Time by App Category")
plt.ylabel("Total Minutes")
plt.tight_layout()
plt.show()

# -----------------------------
# Plot 3: Hourly activity
# -----------------------------
plt.figure(figsize=(8, 5))
sns.barplot(data=hourly_activity, x="hour", y="duration_min")
plt.title("Activity by Hour of Day")
plt.xlabel("Hour")
plt.ylabel("Total Minutes")
plt.tight_layout()
plt.show()

# -----------------------------
# Clustering (daily behavior)
# -----------------------------
daily_category_usage = (
    df.groupby(["date", "category"])["duration_min"]
    .sum()
    .unstack(fill_value=0)
)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(daily_category_usage)

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

daily_category_usage["cluster"] = clusters

cluster_labels = {
    0: "Balanced",
    1: "Work Heavy",
    2: "Leisure Heavy"
}

daily_category_usage["behavior"] = daily_category_usage["cluster"].map(cluster_labels)

print("\nDaily behavior labels:")
print(daily_category_usage[["behavior"]])

# -----------------------------
# PCA visualization
# -----------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=X_pca[:, 0],
    y=X_pca[:, 1],
    hue=daily_category_usage["behavior"],
    s=100
)
plt.title("Daily Behavior Clusters (PCA)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.tight_layout()
plt.show()

# -----------------------------
# Save results
# -----------------------------
daily_category_usage.to_csv("daily_behavior_clusters.csv")
print("\nSaved: daily_behavior_clusters.csv")
