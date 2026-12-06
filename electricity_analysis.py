"""
Electricity Consumption Analysis
Subject : Data Analysis and Data Visualization
Tools   : Python, pandas, numpy, matplotlib

Steps
 1. Create / load dataset
 2. Data cleaning (missing values, outliers)
 3. Exploratory analysis (statistics, trends, correlation)
 4. Visualization (8 charts)
 5. Simple forecast
 6. Save charts + summary into a PDF report

Note: the dataset is SYNTHETIC (generated with a fixed random seed) but it is
modelled on realistic patterns: summer peak, sector-wise demand, weekday/weekend
effect and yearly growth. To use real data, replace load_data() with
pd.read_csv("your_file.csv") using the same column names.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

np.random.seed(42)
plt.rcParams.update({"figure.figsize": (10, 5.5), "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 10})

# ------------------------------------------------------------------
# 1. DATASET
# ------------------------------------------------------------------
def generate_data():
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    base = {"Residential": 40, "Commercial": 25, "Industrial": 60, "Agricultural": 30}
    temp_sens = {"Residential": 0.9, "Commercial": 0.6, "Industrial": 0.2, "Agricultural": 0.4}
    weekend_eff = {"Residential": 1.08, "Commercial": 0.80, "Industrial": 0.85, "Agricultural": 1.0}
    rows = []
    day = dates.dayofyear.values
    # temperature: hot summers (peak ~ day 160), mild winters
    temperature = 25 + 12 * np.sin(2 * np.pi * (day - 105) / 365) + np.random.normal(0, 1.8, len(dates))
    for sector in base:
        years = (dates.year - 2023).values
        growth = 1 + 0.045 * years + 0.0001 * np.arange(len(dates)) / 3
        cooling = 1 + temp_sens[sector] * np.clip(temperature - 28, 0, None) / 28
        weekend = np.where(dates.dayofweek >= 5, weekend_eff[sector], 1.0)
        noise = np.random.normal(1, 0.04, len(dates))
        cons = base[sector] * growth * cooling * weekend * noise
        for d, t, c in zip(dates, temperature, cons):
            rows.append((d, sector, round(t, 1), round(c, 2)))
    df = pd.DataFrame(rows, columns=["date", "sector", "temperature_c", "consumption_mu"])
    # inject dirty data so the cleaning step has real work to do
    idx = np.random.choice(df.index, 40, replace=False)
    df.loc[idx, "consumption_mu"] = np.nan
    idx = np.random.choice(df.index, 15, replace=False)
    df.loc[idx, "consumption_mu"] = df.loc[idx, "consumption_mu"] * 4
    return df


def load_data():
    df = generate_data()
    df.to_csv("electricity_consumption_raw.csv", index=False)
    return df


# ------------------------------------------------------------------
# 2. CLEANING
# ------------------------------------------------------------------
def clean_data(df):
    log = {}
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    log["rows"] = len(df)
    log["missing_before"] = int(df["consumption_mu"].isna().sum())
    log["duplicates"] = int(df.duplicated(["date", "sector"]).sum())
    df = df.drop_duplicates(["date", "sector"])

    # outliers: IQR rule per sector, replaced with NaN then interpolated
    out_total = 0
    for s, g in df.groupby("sector"):
        q1, q3 = g["consumption_mu"].quantile([0.25, 0.75])
        hi = q3 + 1.5 * (q3 - q1) + 0.5 * (q3 - q1)  # slightly lenient upper fence
        mask = (df["sector"] == s) & (df["consumption_mu"] > hi * 1.3)
        out_total += int(mask.sum())
        df.loc[mask, "consumption_mu"] = np.nan
    log["outliers_removed"] = out_total

    df = df.sort_values(["sector", "date"])
    df["consumption_mu"] = df.groupby("sector")["consumption_mu"].transform(
        lambda s: s.interpolate(limit_direction="both"))
    log["missing_after"] = int(df["consumption_mu"].isna().sum())

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["weekday"] = df["date"].dt.day_name()
    df["is_weekend"] = df["date"].dt.dayofweek >= 5
    df["season"] = df["month"].map(lambda m: "Winter" if m in (12, 1, 2) else
                                   "Summer" if m in (3, 4, 5, 6) else
                                   "Monsoon" if m in (7, 8, 9) else "Post-monsoon")
    df.to_csv("electricity_consumption_clean.csv", index=False)
    return df, log


# ------------------------------------------------------------------
# 3. ANALYSIS + 4. VISUALIZATION
# ------------------------------------------------------------------
def main():
    raw = load_data()
    df, log = clean_data(raw)
    findings = []
    figs = []

    # ---- total daily consumption
    daily = df.groupby("date")["consumption_mu"].sum()
    temp_daily = df.groupby("date")["temperature_c"].mean()

    # Chart 1: daily total + 30-day rolling average
    fig, ax = plt.subplots()
    ax.plot(daily.index, daily.values, color="#9ecae1", lw=0.8, label="Daily total")
    ax.plot(daily.index, daily.rolling(30).mean(), color="#08519c", lw=2, label="30-day average")
    ax.set(title="Chart 1: Total Daily Electricity Consumption (2023-2025)",
           xlabel="Date", ylabel="Consumption (Million Units)")
    ax.legend()
    figs.append(fig)

    # Chart 2: yearly total by sector (stacked bar) + growth
    yearly = df.pivot_table(index="year", columns="sector", values="consumption_mu", aggfunc="sum")
    fig, ax = plt.subplots()
    yearly.plot(kind="bar", stacked=True, ax=ax, colormap="tab10", rot=0)
    ax.set(title="Chart 2: Yearly Consumption by Sector", xlabel="Year", ylabel="Million Units")
    figs.append(fig)
    tot = yearly.sum(axis=1)
    growth = tot.pct_change().dropna() * 100
    findings.append(f"Total consumption rose from {tot.iloc[0]:,.0f} MU (2023) to {tot.iloc[-1]:,.0f} MU (2025); "
                    f"average yearly growth is {growth.mean():.1f}%.")

    # Chart 3: sector share (pie)
    share = df.groupby("sector")["consumption_mu"].sum()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(share, labels=share.index, autopct="%1.1f%%", startangle=90,
           colors=["#3182bd", "#e6550d", "#31a354", "#756bb1"])
    ax.set_title("Chart 3: Share of Total Consumption by Sector")
    ax.grid(False)
    figs.append(fig)
    top = share.idxmax()
    findings.append(f"{top} is the largest consumer with {share.max() / share.sum() * 100:.1f}% of total demand.")

    # Chart 4: monthly average (seasonality) by sector
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly = df.pivot_table(index="month_name", columns="sector", values="consumption_mu",
                             aggfunc="mean").reindex(month_order)
    fig, ax = plt.subplots()
    monthly.plot(marker="o", ax=ax)
    ax.set(title="Chart 4: Average Daily Consumption by Month and Sector",
           xlabel="Month", ylabel="Avg Daily Consumption (MU)")
    figs.append(fig)
    mtot = monthly.sum(axis=1)
    findings.append(f"Peak demand month is {mtot.idxmax()} and lowest is {mtot.idxmin()} "
                    f"(peak is {(mtot.max() / mtot.min() - 1) * 100:.0f}% higher).")

    # Chart 5: temperature vs consumption scatter with regression
    x = temp_daily.values
    y = daily.values
    r = np.corrcoef(x, y)[0, 1]
    slope, intercept = np.polyfit(x, y, 1)
    fig, ax = plt.subplots()
    ax.scatter(x, y, s=10, alpha=0.5, color="#e6550d")
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, slope * xs + intercept, color="black", lw=2, label=f"Trend line (r = {r:.2f})")
    ax.set(title="Chart 5: Temperature vs Total Daily Consumption",
           xlabel="Temperature (°C)", ylabel="Consumption (MU)")
    ax.legend()
    figs.append(fig)
    findings.append(f"Temperature and consumption are strongly correlated (r = {r:.2f}); "
                    f"each +1°C adds about {slope:.1f} MU per day across all sectors.")

    # Chart 6: heatmap month x sector (normalised)
    heat = monthly.div(monthly.mean())
    fig, ax = plt.subplots()
    im = ax.imshow(heat.T.values, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(12)); ax.set_xticklabels(month_order)
    ax.set_yticks(range(4)); ax.set_yticklabels(heat.columns)
    for i in range(4):
        for j in range(12):
            ax.text(j, i, f"{heat.T.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.grid(False)
    fig.colorbar(im, label="Consumption relative to sector average")
    ax.set_title("Chart 6: Seasonal Demand Heatmap (1.00 = sector average)")
    figs.append(fig)

    # Chart 7: weekday vs weekend box plot
    fig, axes = plt.subplots(1, 4, figsize=(11, 5), sharey=False)
    for ax, s in zip(axes, sorted(df["sector"].unique())):
        g = df[df["sector"] == s]
        ax.boxplot([g[~g["is_weekend"]]["consumption_mu"], g[g["is_weekend"]]["consumption_mu"]],
                   patch_artist=True, boxprops=dict(facecolor="#c6dbef"))
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Weekday", "Weekend"])
        ax.set_title(s)
    axes[0].set_ylabel("Consumption (MU)")
    fig.suptitle("Chart 7: Weekday vs Weekend Consumption by Sector")
    figs.append(fig)
    wk = df.groupby(["sector", "is_weekend"])["consumption_mu"].mean().unstack()
    chg = (wk[True] / wk[False] - 1) * 100
    findings.append("Weekend vs weekday change: " + ", ".join(f"{k} {v:+.0f}%" for k, v in chg.items()) + ".")

    # Chart 8: season comparison (bar) + forecast
    season = df.groupby("season")["consumption_mu"].sum() / df["year"].nunique()
    season = season.reindex(["Winter", "Summer", "Monsoon", "Post-monsoon"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].bar(season.index, season.values, color=["#6baed6", "#fb6a4a", "#74c476", "#fd8d3c"])
    axes[0].set(title="Average Yearly Consumption by Season", ylabel="Million Units")
    # forecast: monthly totals, linear trend + seasonal index
    mt = daily.resample("MS").sum()
    t = np.arange(len(mt))
    b1, b0 = np.polyfit(t, mt.values, 1)
    detr = mt.values - (b1 * t + b0)
    sidx = pd.Series(detr, index=mt.index.month).groupby(level=0).mean()
    ft = np.arange(len(mt), len(mt) + 6)
    fdates = pd.date_range(mt.index[-1] + pd.offsets.MonthBegin(1), periods=6, freq="MS")
    fvals = b1 * ft + b0 + np.array([sidx[d.month] for d in fdates])
    axes[1].plot(mt.index, mt.values, label="Actual monthly total", color="#08519c")
    axes[1].plot(fdates, fvals, "o--", color="#d62728", label="Forecast (next 6 months)")
    axes[1].set(title="Monthly Total with 6-Month Forecast", ylabel="Million Units")
    axes[1].legend()
    fig.suptitle("Chart 8: Seasonal Comparison and Forecast")
    figs.append(fig)
    findings.append("Linear-trend + seasonal-index forecast for Jan-Jun 2026: " +
                    ", ".join(f"{d.strftime('%b')} {v:,.0f} MU" for d, v in zip(fdates, fvals)) + ".")

    # ---- descriptive statistics table
    stats = df.groupby("sector")["consumption_mu"].agg(["mean", "median", "std", "min", "max"]).round(2)
    print("\nCleaning log:", log)
    print("\nDescriptive statistics (MU/day):\n", stats)
    print("\nKey findings:")
    for i, f in enumerate(findings, 1):
        print(f" {i}. {f}")
    stats.to_csv("descriptive_statistics.csv")

    # ---- PDF report
    with PdfPages("Electricity_Consumption_Analysis_Report.pdf") as pdf:
        # title / summary page
        fig = plt.figure(figsize=(8.5, 11)); fig.patch.set_facecolor("white")
        fig.text(0.5, 0.92, "Electricity Consumption Analysis", ha="center", fontsize=22, weight="bold")
        fig.text(0.5, 0.885, "Data Analysis and Data Visualization - Project A6", ha="center", fontsize=12)
        body = ["OBJECTIVE",
                "Analyse electricity demand across four sectors (Residential, Commercial,",
                "Industrial, Agricultural) from 2023 to 2025 to find trends, seasonality,",
                "the effect of temperature, and to forecast near-term demand.", "",
                "DATASET",
                f"{log['rows']:,} daily records | columns: date, sector, temperature_c, consumption_mu",
                "(consumption in Million Units). Synthetic data modelled on real demand patterns.", "",
                "DATA CLEANING",
                f"Missing values: {log['missing_before']} found -> {log['missing_after']} remaining (interpolated)",
                f"Outliers removed using IQR rule: {log['outliers_removed']} (replaced by interpolation)",
                f"Duplicates removed: {log['duplicates']}", "",
                "KEY FINDINGS"]
        y = 0.82
        for line in body:
            weight = "bold" if line.isupper() and line else "normal"
            fig.text(0.08, y, line, fontsize=10.5, weight=weight); y -= 0.027
        import textwrap
        for i, f in enumerate(findings, 1):
            for j, l in enumerate(textwrap.wrap(f"{i}. {f}", 95)):
                fig.text(0.08, y, ("   " if j else "") + l, fontsize=10); y -= 0.025
        y -= 0.01
        fig.text(0.08, y, "CONCLUSION", fontsize=10.5, weight="bold"); y -= 0.027
        for l in textwrap.wrap("Demand is driven mainly by temperature and season, with the industrial and "
                               "residential sectors dominating. Utilities should plan extra capacity for "
                               "summer months and expect steady yearly growth.", 95):
            fig.text(0.08, y, l, fontsize=10); y -= 0.025
        pdf.savefig(fig); plt.close(fig)
        for f in figs:
            f.tight_layout(rect=[0, 0, 1, 0.96]) if f._suptitle else f.tight_layout()
            pdf.savefig(f)
    for i, f in enumerate(figs, 1):
        f.savefig(f"chart_{i}.png", dpi=130)
    print("\nSaved: report PDF, 8 chart PNGs, raw and clean CSVs.")


if __name__ == "__main__":
    main()
