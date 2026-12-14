"""Exploratory Data Analysis of retail transaction data (NextHikes internship project).

Usage: python retail_eda.py
Keep retail_large_dataset.csv in the same folder. Tables print to the console
and charts are saved to the figures/ folder.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")


# ----------------------------------------------------------------------
# 1. Setup and data quality
# ----------------------------------------------------------------------
print("\n=== 1. Setup and data quality ===")

import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)
_figure_count = 0


def display(obj):
    """Print a table in full."""
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(obj)


def save_fig():
    """Save the current chart and close it."""
    global _figure_count
    _figure_count += 1
    plt.savefig(FIG_DIR / f"figure_{_figure_count:02d}.png", dpi=120, bbox_inches="tight")
    plt.close("all")

sns.set_theme(style="whitegrid")
df = pd.read_csv("retail_large_dataset.csv", parse_dates=["order_date"])
print("Shape:", df.shape)
display(df.head())

display(pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(), "unique": df.nunique()}))
print("Duplicate rows:", df.duplicated().sum(), "| Duplicate order IDs:", df.order_id.duplicated().sum())
expected = df.product_price * df.quantity * (1 - df.discount_percentage/100)
print("Largest gap between final_price and price x qty x (1 - discount):", round((df.final_price-expected).abs().max(), 4))
print("Date range:", df.order_date.min().date(), "to", df.order_date.max().date())


# ----------------------------------------------------------------------
# 2. Univariate analysis
# ----------------------------------------------------------------------
print("\n=== 2. Univariate analysis ===")

num = ["age","product_price","quantity","discount_percentage","final_price","delivery_days"]
summary = df[num].agg(["mean","median","std","min","max","skew","kurt"]).T
display(summary.rename(columns={"kurt":"excess_kurtosis"}).round(3))

fig, axes = plt.subplots(3, 2, figsize=(13, 11))
for ax, c in zip(axes.flat, num):
    disc = c in ["age","quantity","discount_percentage","delivery_days"]
    sns.histplot(df[c], ax=ax, discrete=disc, bins="auto" if disc else 50)
    ax.axvline(df[c].mean(), color="red", ls="--", label="mean")
    ax.axvline(df[c].median(), color="black", label="median")
    ax.set_title(c); ax.legend()
plt.tight_layout(); save_fig()


# ----------------------------------------------------------------------
# 2.2 Categorical variables
# ----------------------------------------------------------------------
print("\n=== 2.2 Categorical variables ===")

cats = ["product_category","customer_segment","payment_method","return_status","shipping_type","gender"]
fig, axes = plt.subplots(3, 2, figsize=(13, 12))
for ax, c in zip(axes.flat, cats):
    pct = df[c].value_counts(normalize=True)*100
    sns.barplot(x=pct.values, y=pct.index, ax=ax)
    ax.bar_label(ax.containers[0], fmt="%.1f%%", padding=2)
    ax.set_title(c); ax.set_xlim(0, pct.max()*1.18); ax.set_xlabel("% of orders"); ax.set_ylabel("")
plt.tight_layout(); save_fig()


# ----------------------------------------------------------------------
# 3. Outlier detection (boxplots, IQR, Z-score)
# ----------------------------------------------------------------------
print("\n=== 3. Outlier detection (boxplots, IQR, Z-score) ===")

fig, axes = plt.subplots(2, 3, figsize=(14, 6))
for ax, c in zip(axes.flat, num):
    sns.boxplot(x=df[c], ax=ax); ax.set_title(c)
plt.tight_layout(); save_fig()
rows = []
for c in num:
    q1, q3 = df[c].quantile([.25,.75]); iqr = q3-q1
    n_iqr = ((df[c] < q1-1.5*iqr) | (df[c] > q3+1.5*iqr)).sum()
    n_z = (np.abs(stats.zscore(df[c])) > 3).sum()
    rows.append((c, q1-1.5*iqr, q3+1.5*iqr, n_iqr, n_z))
display(pd.DataFrame(rows, columns=["variable","lower_fence","upper_fence","IQR_outliers","Z_outliers"]))

q1, q3 = df.final_price.quantile([.25,.75])
out = df[df.final_price > q3 + 1.5*(q3-q1)]
print(f"Outlier orders: {len(out):,} ({len(out)/len(df):.2%}), revenue share: {out.final_price.sum()/df.final_price.sum():.2%}")
print("Quantity values:", out.quantity.value_counts().to_dict())
print(f"Lowest unit price: {out.product_price.min():,} | highest discount: {out.discount_percentage.max()}%")
display((out.product_category.value_counts(normalize=True)*100).round(1))


# ----------------------------------------------------------------------
# 4. Bivariate analysis
# ----------------------------------------------------------------------
print("\n=== 4. Bivariate analysis ===")

s = df.sample(3000, random_state=42)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.scatterplot(data=s, x="product_price", y="final_price", hue="quantity", palette="viridis", s=10, ax=ax[0])
sns.boxplot(data=df, x="quantity", y="final_price", ax=ax[1])
sns.scatterplot(data=s, x="age", y="final_price", s=8, ax=ax[2])
plt.tight_layout(); save_fig()


# ----------------------------------------------------------------------
# 4.2 Numerical vs. categorical, with significance tests
# ----------------------------------------------------------------------
print("\n=== 4.2 Numerical vs. categorical, with significance tests ===")

def anova(cat, val):
    groups = [g[val].values for _, g in df.groupby(cat)]
    F, p = stats.f_oneway(*groups)
    means = df.groupby(cat)[val].transform("mean")
    eta2 = ((means-df[val].mean())**2).sum() / ((df[val]-df[val].mean())**2).sum()
    display(df.groupby(cat)[val].agg(["count","mean","median"]).round(2))
    print(f"ANOVA {val} by {cat}: F={F:.3f}, p={p:.3f}, eta squared={eta2:.6f}\n")
anova("customer_segment","final_price")
anova("product_category","final_price")
display(anova("shipping_type","delivery_days"))


# ----------------------------------------------------------------------
# 4.3 Categorical vs. categorical: what is linked to returns?
# ----------------------------------------------------------------------
print("\n=== 4.3 Categorical vs. categorical: what is linked to returns? ===")

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for a, c in zip(ax, ["product_category","shipping_type","delivery_days"]):
    rate = df.groupby(c).return_status.apply(lambda x: (x=="Yes").mean()*100)
    sns.barplot(x=rate.index, y=rate.values, ax=a)
    a.set_title(f"Return rate (%) by {c}"); a.set_ylim(0, 20); a.tick_params(axis="x", rotation=45)
plt.tight_layout(); save_fig()
for c in ["product_category","customer_segment","shipping_type","payment_method","delivery_days"]:
    t = pd.crosstab(df[c], df.return_status)
    chi2, p, dof, _ = stats.chi2_contingency(t)
    V = np.sqrt(chi2/(len(df)*(min(t.shape)-1)))
    print(f"{c:18s} chi2={chi2:7.2f}  p={p:.3f}  Cramer's V={V:.4f}")


# ----------------------------------------------------------------------
# 5. Correlation analysis
# ----------------------------------------------------------------------
print("\n=== 5. Correlation analysis ===")

d = df.assign(returned=(df.return_status=="Yes").astype(int),
              revenue_per_unit=df.final_price/df.quantity)
plt.figure(figsize=(9,7))
sns.heatmap(d[num+["revenue_per_unit","returned"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Pearson correlation"); save_fig()

from numpy.linalg import inv
X = ["age","product_price","quantity","discount_percentage","delivery_days"]
display(pd.Series(np.diag(inv(df[X].corr().values)), index=X, name="VIF").round(3))


# ----------------------------------------------------------------------
# 6. Multivariate analysis
# ----------------------------------------------------------------------
print("\n=== 6. Multivariate analysis ===")

df["discount_band"] = pd.cut(df.discount_percentage, [-1,10,20,30], labels=["0-10%","11-20%","21-30%"])
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for a, f, title in [(ax[0],"mean","Average order value"), (ax[1],"sum","Total revenue (crore)")]:
    t = df.pivot_table(index="product_category", columns="discount_band", values="final_price", aggfunc=f, observed=True)
    if f=="sum": t = t/1e7
    sns.heatmap(t, annot=True, fmt=".0f" if f=="mean" else ".1f", cmap="YlGnBu", ax=a); a.set_title(title)
plt.tight_layout(); save_fig()
display(df.groupby("discount_band", observed=True).agg(orders=("order_id","count"), avg_qty=("quantity","mean"), avg_value=("final_price","mean")).round(2))


# ----------------------------------------------------------------------
# 6.2 Customer segment × age × spending
# ----------------------------------------------------------------------
print("\n=== 6.2 Customer segment × age × spending ===")

df["age_group"] = pd.cut(df.age, [17,29,45,65], labels=["18-29","30-45","46-65"])
t = df.pivot_table(index="customer_segment", columns="age_group", values="final_price", observed=True)
sns.heatmap(t, annot=True, fmt=".0f", cmap="YlOrRd"); plt.title("Average order value"); save_fig()
g = [x.final_price.values for _, x in df.groupby(["customer_segment","age_group"], observed=True)]
print("ANOVA across the 9 groups: p = %.3f" % stats.f_oneway(*g).pvalue)


# ----------------------------------------------------------------------
# 6.3 Delivery days × shipping type × return status
# ----------------------------------------------------------------------
print("\n=== 6.3 Delivery days × shipping type × return status ===")

r = df.assign(returned=(df.return_status=="Yes")*100)
plt.figure(figsize=(11,4))
sns.lineplot(data=r, x="delivery_days", y="returned", hue="shipping_type", marker="o", errorbar=("ci",95), n_boot=300, seed=1)
plt.ylabel("Return rate (%)"); plt.ylim(10,20); save_fig()


# ----------------------------------------------------------------------
# 7. Time trend
# ----------------------------------------------------------------------
print("\n=== 7. Time trend ===")

m = df.set_index("order_date").resample("MS").final_price.sum()/1e7
m.plot(figsize=(12,4), marker="o", title="Monthly revenue (crore)"); plt.ylim(0); save_fig()
y = df.groupby(df.order_date.dt.year).agg(orders=("order_id","count"), revenue_crore=("final_price", lambda x: x.sum()/1e7))
display(y.round(2))

v = np.sort(df.final_price.values)[::-1]
for share in [0.10, 0.20]:
    print(f"Top {share:.0%} of orders = {v[:int(len(v)*share)].sum()/v.sum():.1%} of revenue")
