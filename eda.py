"""
Customer Churn — Exploratory Data Analysis
Dataset: IBM Telco Customer Churn (used as a proxy for a Banking / Payments / Cards customer base)
Author: <your name>
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ----------------------------------------------------------------------
# 1. LOAD & CLEAN
# ----------------------------------------------------------------------
RAW = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(RAW)
# TotalCharges has 11 blank strings -> all are tenure==0 (never billed yet)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
df["Churn_flag"] = (df["Churn"] == "Yes").astype(int)
df["tenure_bucket"] = pd.cut(
    df["tenure"], bins=[-1, 6, 12, 24, 48, 72],
    labels=["0-6m", "6-12m", "1-2y", "2-4y", "4-6y"],
)

RATE = df["Churn_flag"].mean() * 100

# ----------------------------------------------------------------------
# 2. STYLE
# ----------------------------------------------------------------------
NAVY, TEAL, CORAL, GREY = "#0B2545", "#13A89E", "#E8505B", "#9AA5B1"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def _strip(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def barh_rate(ax, col, title, order=None):
    g = df.groupby(col)["Churn_flag"].mean() * 100
    g = g.reindex(order) if order else g.sort_values()
    colors = [CORAL if v >= RATE else TEAL for v in g.values]
    ax.barh(range(len(g)), g.values, color=colors)
    ax.set_yticks(range(len(g)))
    ax.set_yticklabels(g.index, fontsize=9)
    ax.axvline(RATE, color=NAVY, ls="--", lw=1)
    for i, v in enumerate(g.values):
        ax.text(v + 0.8, i, f"{v:.0f}%", va="center", fontsize=8.5,
                color=NAVY, fontweight="bold")
    ax.set_xlim(0, max(g.values) * 1.18)
    ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY, pad=8)
    _strip(ax)


# ----------------------------------------------------------------------
# 3. DASHBOARD
# ----------------------------------------------------------------------
fig = plt.figure(figsize=(15, 11))
fig.suptitle("Customer Churn — Exploratory Analysis  |  Telco (proxy for Banking/Payments portfolio)",
             fontsize=15, fontweight="bold", color=NAVY, x=0.5, y=0.98)
fig.text(0.5, 0.945,
         f"7,043 customers   ·   overall churn rate {RATE:.1f}%   ·   target: retention drivers for a payments/cards customer base",
         ha="center", fontsize=10, color=GREY)

gs = fig.add_gridspec(3, 3, hspace=0.55, wspace=0.30, top=0.90,
                      bottom=0.06, left=0.07, right=0.97)

barh_rate(fig.add_subplot(gs[0, 0]), "Contract", "Contract type",
          order=["Two year", "One year", "Month-to-month"])
barh_rate(fig.add_subplot(gs[0, 1]), "PaymentMethod", "Payment method")

ax3 = fig.add_subplot(gs[0, 2])
g = df.groupby("tenure_bucket")["Churn_flag"].mean() * 100
ax3.plot(range(len(g)), g.values, marker="o", color=CORAL, lw=2.5, ms=8)
ax3.fill_between(range(len(g)), g.values, alpha=0.12, color=CORAL)
ax3.set_xticks(range(len(g)))
ax3.set_xticklabels(g.index, fontsize=9)
ax3.axhline(RATE, color=NAVY, ls="--", lw=1)
for i, v in enumerate(g.values):
    ax3.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8.5, fontweight="bold", color=NAVY)
ax3.set_ylim(0, 62)
ax3.set_title("Account age (tenure)", fontsize=11, fontweight="bold", color=NAVY, pad=8)
_strip(ax3)

barh_rate(fig.add_subplot(gs[1, 0]), "InternetService", "Service tier (InternetService)")
barh_rate(fig.add_subplot(gs[1, 1]), "TechSupport", "Has support add-on")

ax6 = fig.add_subplot(gs[1, 2])
seg = {
    "Senior": df[df.SeniorCitizen == "Yes"]["Churn_flag"].mean() * 100,
    "Non-senior": df[df.SeniorCitizen == "No"]["Churn_flag"].mean() * 100,
    "No dependents": df[df.Dependents == "No"]["Churn_flag"].mean() * 100,
    "Has dependents": df[df.Dependents == "Yes"]["Churn_flag"].mean() * 100,
}
ks, vs = list(seg.keys()), list(seg.values())
ax6.barh(range(len(ks)), vs, color=[CORAL if v >= RATE else TEAL for v in vs])
ax6.set_yticks(range(len(ks)))
ax6.set_yticklabels(ks, fontsize=9)
ax6.axvline(RATE, color=NAVY, ls="--", lw=1)
for i, v in enumerate(vs):
    ax6.text(v + 0.8, i, f"{v:.0f}%", va="center", fontsize=8.5, fontweight="bold", color=NAVY)
ax6.set_xlim(0, max(vs) * 1.18)
ax6.set_title("Demographics", fontsize=11, fontweight="bold", color=NAVY, pad=8)
_strip(ax6)

ax7 = fig.add_subplot(gs[2, 0])
ax7.hist(df[df.Churn == "No"]["MonthlyCharges"], bins=30, alpha=0.7, color=TEAL, label="Retained")
ax7.hist(df[df.Churn == "Yes"]["MonthlyCharges"], bins=30, alpha=0.7, color=CORAL, label="Churned")
ax7.set_title("Monthly spend distribution", fontsize=11, fontweight="bold", color=NAVY, pad=8)
ax7.set_xlabel("Monthly charges")
ax7.legend(fontsize=8, frameon=False)
_strip(ax7)

ax8 = fig.add_subplot(gs[2, 1])
sample = df.sample(2500, random_state=1)
for lab, c in [("No", TEAL), ("Yes", CORAL)]:
    s = sample[sample.Churn == lab]
    ax8.scatter(s["tenure"], s["MonthlyCharges"], s=8, alpha=0.4, color=c, label=lab)
ax8.set_title("Tenure × Monthly spend", fontsize=11, fontweight="bold", color=NAVY, pad=8)
ax8.set_xlabel("Tenure (months)")
ax8.set_ylabel("Monthly charges")
ax8.legend(fontsize=8, frameon=False, title="Churn")
_strip(ax8)

ax9 = fig.add_subplot(gs[2, 2])
ax9.axis("off")
prof = df.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]].mean()
ax9.set_title("Profile: churned vs retained", fontsize=11, fontweight="bold", color=NAVY, pad=8)
rows = [
    ("Avg tenure (mo.)", f"{prof.loc['No','tenure']:.0f}", f"{prof.loc['Yes','tenure']:.0f}"),
    ("Avg monthly", f"${prof.loc['No','MonthlyCharges']:.0f}", f"${prof.loc['Yes','MonthlyCharges']:.0f}"),
    ("Avg lifetime", f"${prof.loc['No','TotalCharges']:.0f}", f"${prof.loc['Yes','TotalCharges']:.0f}"),
]
ax9.text(0.50, 0.92, "Retained", fontweight="bold", color=TEAL, fontsize=9.5,
         transform=ax9.transAxes, ha="center")
ax9.text(0.82, 0.92, "Churned", fontweight="bold", color=CORAL, fontsize=9.5,
         transform=ax9.transAxes, ha="center")
y = 0.76
for lab, a, b in rows:
    ax9.text(0.0, y, lab, fontsize=9, transform=ax9.transAxes, color=NAVY)
    ax9.text(0.50, y, a, fontsize=9.5, transform=ax9.transAxes, ha="center", fontweight="bold")
    ax9.text(0.82, y, b, fontsize=9.5, transform=ax9.transAxes, ha="center", fontweight="bold")
    y -= 0.16
ax9.text(0.0, y - 0.02,
         "Churners are newer, pay MORE per month,\nyet deliver lower captured lifetime value.",
         fontsize=8.5, transform=ax9.transAxes, color=GREY, style="italic")

fig.legend(handles=[
    Patch(color=CORAL, label="Above-average churn"),
    Patch(color=TEAL, label="Below-average churn"),
    plt.Line2D([0], [0], color=NAVY, ls="--", label=f"Overall avg ({RATE:.0f}%)"),
], loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))

plt.savefig("figures/01_eda_dashboard.png", dpi=140, bbox_inches="tight", facecolor="white")
print("Saved figures/01_eda_dashboard.png")
