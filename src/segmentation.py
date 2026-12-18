"""Customer Segmentation with K-Means (RFM + behaviour + demographics)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

sns.set_theme(style="whitegrid"); OUT = "outputs/"; R = []
def save(n): plt.tight_layout(); plt.savefig(OUT + n, dpi=140); plt.close()

df = pd.read_csv("data/customers.csv")
R.append(f"Customers: {len(df)} | missing: {int(df.isna().sum().sum())} | duplicates: {int(df.duplicated().sum())}")

# ---------- 1. EXPLORE ----------
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for a, c in zip(ax.ravel(), ["age", "annual_income_k", "orders", "days_since_last_purchase", "avg_order_value", "discount_usage_pct"]):
    sns.histplot(df[c], kde=True, ax=a, color="#3b528b"); a.set_title(c)
save("01_distributions.png")

# ---------- 2. FEATURES ----------
feats = ["days_since_last_purchase", "orders", "total_spend", "avg_order_value", "discount_usage_pct", "online_share_pct", "age", "annual_income_k"]
X = df[feats].copy(); X["total_spend"] = np.log1p(X["total_spend"]); X["avg_order_value"] = np.log1p(X["avg_order_value"])
Xs = StandardScaler().fit_transform(X)

# ---------- 3. CHOOSE K ----------
ks = range(2, 9); inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
    inertia.append(km.inertia_); sil.append(silhouette_score(Xs, km.labels_))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(list(ks), inertia, "o-"); ax[0].set_title("Elbow Method"); ax[0].set_xlabel("k"); ax[0].set_ylabel("Inertia")
ax[1].plot(list(ks), sil, "o-", color="#21918c"); ax[1].set_title("Silhouette Score"); ax[1].set_xlabel("k")
save("02_choose_k.png")
R.append("Silhouette by k: " + ", ".join(f"k={k}: {s:.3f}" for k, s in zip(ks, sil)))
K = 4
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Xs)
df["cluster"] = km.labels_
R.append(f"Chosen k = {K} (silhouette {silhouette_score(Xs, km.labels_):.3f})")

# ---------- 4. PROFILE & NAME SEGMENTS ----------
prof = df.groupby("cluster")[feats].mean()
# rule-based, reproducible naming from centroids
names = {}
rem = set(prof.index)
n_lapsed = prof.loc[list(rem), "days_since_last_purchase"].idxmax(); names[n_lapsed] = "At-Risk / Lapsed"; rem.discard(n_lapsed)
n_champ = prof.loc[list(rem), "total_spend"].idxmax(); names[n_champ] = "Loyal Champions"; rem.discard(n_champ)
n_deal = prof.loc[list(rem), "discount_usage_pct"].idxmax(); names[n_deal] = "Deal Seekers"; rem.discard(n_deal)
names[rem.pop()] = "New / Occasional Buyers"
df["segment"] = df.cluster.map(names)
order = ["Loyal Champions", "Deal Seekers", "New / Occasional Buyers", "At-Risk / Lapsed"]
colors = dict(zip(order, ["#440154", "#21918c", "#fde725", "#c0392b"]))

seg = df.groupby("segment").agg(customers=("customer_id", "count"), avg_age=("age", "mean"), avg_income_k=("annual_income_k", "mean"),
        avg_orders=("orders", "mean"), avg_recency_days=("days_since_last_purchase", "mean"), avg_order_value=("avg_order_value", "mean"),
        avg_total_spend=("total_spend", "mean"), discount_pct=("discount_usage_pct", "mean"), online_pct=("online_share_pct", "mean"),
        revenue=("total_spend", "sum")).reindex(order)
seg["customer_share_%"] = seg.customers / seg.customers.sum() * 100
seg["revenue_share_%"] = seg.revenue / seg.revenue.sum() * 100
seg.round(1).to_csv(OUT + "segment_profile.csv")
R.append("SEGMENT PROFILE\n" + seg.round(1).T.to_string())
df.to_csv("data/customers_segmented.csv", index=False)

# ---------- 5. VISUALS ----------
pca = PCA(n_components=2, random_state=42); Z = pca.fit_transform(Xs)
plt.figure(figsize=(8, 6.5))
sns.scatterplot(x=Z[:, 0], y=Z[:, 1], hue=df.segment, hue_order=order, palette=colors, s=22, alpha=.75)
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})"); plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
plt.title("Customer Segments (PCA projection)"); save("03_segments_pca.png")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
seg["customers"].plot.pie(ax=ax[0], autopct="%1.0f%%", colors=[colors[s] for s in order], ylabel="", wedgeprops={"edgecolor": "w"}); ax[0].set_title("Share of Customers")
seg["revenue"].plot.pie(ax=ax[1], autopct="%1.0f%%", colors=[colors[s] for s in order], ylabel="", wedgeprops={"edgecolor": "w"}); ax[1].set_title("Share of Revenue")
save("04_size_vs_revenue.png")

z = (prof.rename(index=names).reindex(order) - prof.mean()) / prof.std(ddof=0)
plt.figure(figsize=(10, 4.5)); sns.heatmap(z, annot=df.groupby("segment")[feats].mean().reindex(order).round(1).values, fmt="", cmap="coolwarm", center=0, cbar_kws={"label": "relative to average (z-score)"})
plt.title("Segment Profile (values = averages, red = above average, blue = below)"); plt.ylabel(""); save("05_segment_heatmap.png")

pref = pd.crosstab(df.segment, df.preferred_category, normalize="index").reindex(order) * 100
plt.figure(figsize=(9, 4.2)); sns.heatmap(pref, annot=True, fmt=".0f", cmap="Blues"); plt.title("Preferred Category by Segment (% of segment)"); plt.ylabel(""); plt.xlabel(""); save("06_category_preference.png")
R.append("Preferred category (% of segment):\n" + pref.round(0).to_string())

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
sns.boxplot(data=df, x="segment", y="age", order=order, hue="segment", palette=colors, ax=ax[0], legend=False)
sns.boxplot(data=df, x="segment", y="annual_income_k", order=order, hue="segment", palette=colors, ax=ax[1], legend=False)
(pd.crosstab(df.segment, df.city_tier, normalize="index").reindex(order) * 100).plot.bar(stacked=True, ax=ax[2], colormap="viridis")
for a, t in zip(ax, ["Age", "Annual Income (k)", "City Tier Mix (%)"]): a.set_title(t); a.set_xlabel(""); a.tick_params(axis="x", rotation=20)
save("07_demographics.png")

open(OUT + "segmentation_report.txt", "w").write("\n\n".join(R)); print("\n\n".join(R))
