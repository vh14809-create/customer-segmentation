"""Generate a synthetic retail customer dataset (demographics + purchase behaviour)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(7)
# latent groups: (share, age, income(k), freq, recency, aov, discount%, online%, category probs)
cats = ["Electronics", "Fashion", "Home & Kitchen", "Groceries", "Beauty", "Sports"]
G = {
 "loyal":   (.22, (44, 8),  (110, 25), (28, 6),  (18, 12),  (3200, 600), (8, 5),   (55, 15), [.30, .15, .25, .10, .10, .10]),
 "deal":    (.30, (28, 5),  (45, 10),  (14, 4),  (45, 25),  (900, 250),  (55, 12), (70, 15), [.10, .30, .10, .25, .15, .10]),
 "newbie":  (.28, (33, 9),  (62, 18),  (3, 1.5), (60, 30),  (1500, 450), (20, 10), (50, 25), [.20, .20, .15, .15, .15, .15]),
 "lapsed":  (.20, (40, 10), (70, 20),  (9, 3),   (230, 60), (1800, 500), (25, 10), (40, 20), [.20, .15, .25, .15, .10, .15]),
}
rows = []
for g, (sh, age, inc, fr, rec, aov, dis, onl, cp) in G.items():
    m = int(2000 * sh)
    f = np.clip(rng.normal(*fr, m), 1, None).round()
    a = np.clip(rng.normal(*aov, m), 150, None)
    rows.append(pd.DataFrame({
        "age": np.clip(rng.normal(*age, m), 18, 75).round(), "annual_income_k": np.clip(rng.normal(*inc, m), 12, 250).round(1),
        "orders": f, "days_since_last_purchase": np.clip(rng.normal(*rec, m), 1, 365).round(),
        "avg_order_value": a.round(0), "total_spend": (f * a).round(0),
        "discount_usage_pct": np.clip(rng.normal(*dis, m), 0, 100).round(1), "online_share_pct": np.clip(rng.normal(*onl, m), 0, 100).round(1),
        "preferred_category": rng.choice(cats, m, p=cp),
        "gender": rng.choice(["Female", "Male"], m, p=[.52, .48]), "city_tier": rng.choice(["Tier 1", "Tier 2", "Tier 3"], m, p=[.45, .35, .20])}))
df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "customer_id", [f"C{10000+i}" for i in range(len(df))])
df.to_csv("data/customers.csv", index=False); print(df.shape)
