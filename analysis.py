"""Who leaves, when, and why: attrition analysis on the IBM HR sample dataset (fictional)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("attrition.csv").drop(columns="rownames")
df["left"] = (df.Attrition == "Yes").astype(int)
overall = df.left.mean()
print(f"Employees {len(df)}, left {df.left.sum()} ({overall:.1%})")

df["tenure_band"] = pd.cut(df.YearsAtCompany, [-1, 1, 3, 5, 10, 50], labels=["0-1", "2-3", "4-5", "6-10", "11+"])
df["age_band"] = pd.cut(df.Age, [17, 25, 35, 45, 60], labels=["18-25", "26-35", "36-45", "46-60"])
df["income_band"] = pd.qcut(df.MonthlyIncome, 4, labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"])
df["promo_gap"] = pd.cut(df.YearsSinceLastPromotion, [-1, 0, 2, 5, 50], labels=["this year", "1-2 yrs", "3-5 yrs", "6+ yrs"])

def rate_table(col):
    g = df.groupby(col, observed=True).left.agg(["size", "sum", "mean"])
    g.columns = ["employees", "left", "rate"]
    return g

def chi_p(col):
    return stats.chi2_contingency(pd.crosstab(df[col], df.left))[1]

cats = ["OverTime", "tenure_band", "JobRole", "BusinessTravel", "MaritalStatus", "age_band", "income_band",
        "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance", "promo_gap", "Department", "Gender", "StockOptionLevel"]
rows = []
for c in cats:
    t = rate_table(c)
    rows.append((c, t.rate.max() - t.rate.min(), chi_p(c), t.rate.idxmax(), t.rate.max(), t.rate.idxmin(), t.rate.min()))
summary = pd.DataFrame(rows, columns=["factor", "spread", "chi2_p", "highest_group", "highest_rate", "lowest_group", "lowest_rate"]).sort_values("spread", ascending=False)
print("\nFactors ranked by gap between highest and lowest group (chi-square p-value):")
print(summary.round(3).to_string(index=False))
summary.round(4).to_csv("factor_summary.csv", index=False)
for c in ["OverTime", "tenure_band", "JobRole", "income_band", "BusinessTravel", "promo_gap"]:
    print(f"\n{c}"); print(rate_table(c).round(3).to_string())

# numeric comparison: leavers vs stayers
print("\nMedians, leavers vs stayers (Mann-Whitney p):")
for c in ["Age", "MonthlyIncome", "YearsAtCompany", "TotalWorkingYears", "DistanceFromHome", "YearsInCurrentRole"]:
    a, b = df[df.left == 1][c], df[df.left == 0][c]
    print(f"  {c:20} {a.median():8.1f} vs {b.median():8.1f}   p = {stats.mannwhitneyu(a, b).pvalue:.4g}")

# several factors at once: logistic regression (odds ratios), to see which survive together
from sklearn.linear_model import LogisticRegression
X = pd.get_dummies(df[["OverTime", "BusinessTravel", "MaritalStatus", "JobRole"]], drop_first=True).astype(float)
for c in ["Age", "MonthlyIncome", "YearsAtCompany", "DistanceFromHome", "YearsSinceLastPromotion", "NumCompaniesWorked"]:
    X[c] = (df[c] - df[c].mean()) / df[c].std()
for c in ["JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance"]:
    X[c + "_low"] = (df[c].isin(["Low", "Bad"])).astype(float)
m = LogisticRegression(max_iter=2000, C=1.0).fit(X, df.left)
odds = pd.Series(np.exp(m.coef_[0]), index=X.columns).sort_values(ascending=False)
print("\nLogistic regression odds ratios (above 1 = more likely to leave; numeric columns per 1 std dev):")
print(odds.round(2).head(8).to_string()); print("...");  print(odds.round(2).tail(5).to_string())
from sklearn.model_selection import cross_val_score
print(f"Cross-validated AUC: {cross_val_score(LogisticRegression(max_iter=2000), X, df.left, cv=5, scoring='roc_auc').mean():.2f}")

# cost of attrition (assumption: replacing someone costs 50% of annual pay)
cost = (df[df.left == 1].MonthlyIncome * 12 * .5).sum()
print(f"\nAssumed cost of {df.left.sum()} leavers at 50% of annual pay: ${cost:,.0f}")
ot = df[(df.OverTime == "Yes")]; print(f"Overtime staff: {len(ot)} ({len(ot)/len(df):.0%}) but {ot.left.sum()} leavers ({ot.left.sum()/df.left.sum():.0%})")

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
def bar(a, t, title, color="#2563eb"):
    a.bar(t.index.astype(str), t.rate * 100, color=color); a.axhline(overall * 100, color="grey", ls="--")
    a.set_title(title); a.set_ylabel("% who left")
    for i, v in enumerate(t.rate * 100): a.text(i, v + .4, f"{v:.0f}%", ha="center", fontsize=8)
bar(ax[0, 0], rate_table("OverTime"), "Overtime")
bar(ax[0, 1], rate_table("tenure_band"), "Years at company")
bar(ax[1, 0], rate_table("income_band"), "Monthly income quartile")
jr = rate_table("JobRole").sort_values("rate")
ax[1, 1].barh(jr.index, jr.rate * 100, color="#0f766e"); ax[1, 1].axvline(overall * 100, color="grey", ls="--")
ax[1, 1].set_title("Job role"); ax[1, 1].tick_params(axis="y", labelsize=8)
fig.suptitle(f"Who leaves? Overall attrition {overall:.1%} (dashed line)")
plt.tight_layout(); plt.savefig("screenshots/1_who_leaves.png", dpi=150)

# When do people leave, and which combinations are riskiest?
t = rate_table("tenure_band")
print("\nShare of all leavers by tenure band:"); print((t["left"] / t["left"].sum()).round(3).to_string())
segs = {
    "Overtime + first 2 years": (df.OverTime == "Yes") & (df.YearsAtCompany <= 2),
    "Overtime + lowest income quartile": (df.OverTime == "Yes") & (df.income_band == "Q1 lowest"),
    "Sales Representative": df.JobRole == "Sales_Representative",
    "Overtime + travels frequently": (df.OverTime == "Yes") & (df.BusinessTravel == "Travel_Frequently"),
    "No overtime, 4+ years": (df.OverTime == "No") & (df.YearsAtCompany >= 4),
}
print("\nSegments:")
seg_rows = []
for name, mask in segs.items():
    n, k = int(mask.sum()), int(df[mask].left.sum())
    seg_rows.append((name, n, k, k / n, k / df.left.sum()))
    print(f"  {name:36} {n:4d} employees, {k:3d} left, rate {k/n:.0%}, share of all leavers {k/df.left.sum():.0%}")

top = pd.concat([odds.head(8), odds.tail(4)]).sort_index(key=lambda s: odds[s])
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(top.index, top.values, color=["#dc2626" if v > 1 else "#16a34a" for v in top.values])
ax.axvline(1, color="black", lw=.8); ax.set_xscale("log")
ax.set_xlabel("Odds ratio (log scale): above 1 = more likely to leave"); ax.set_title("What stands out when factors are considered together")
plt.tight_layout(); plt.savefig("screenshots/2_odds_ratios.png", dpi=150)
