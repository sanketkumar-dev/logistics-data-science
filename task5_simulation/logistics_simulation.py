from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

# Resolve project root dynamically from D:\logistics-data-science\task5_simulation\
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "dataco_cleaned.csv"
OUT_DIR = ROOT_DIR / "task5_simulation" / "outputs"
REPORT_PATH = ROOT_DIR / "reports" / "Task5_Simulation_Report.docx"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

RNG_SEED = 42
N_DAYS = 90
N_REPS = 1000

# Map DataCo 'market' values to the 3 regional hubs modeled in Task 4
MARKET_TO_HUB = {
    "USCA": "WH_NorthAmerica",
    "LATAM": "WH_NorthAmerica",
    "Europe": "WH_Europe",
    "Africa": "WH_Europe",
    "Pacific Asia": "WH_AsiaPacific",
}

HUB_COST_PARAMS = {
    "WH_NorthAmerica": {"unit_holding_cost": 0.42, "unit_stockout_cost": 14.50, "fixed_order_cost": 850.0, "unit_shipping_cost": 14.80},
    "WH_Europe": {"unit_holding_cost": 0.45, "unit_stockout_cost": 15.80, "fixed_order_cost": 920.0, "unit_shipping_cost": 15.40},
    "WH_AsiaPacific": {"unit_holding_cost": 0.38, "unit_stockout_cost": 13.90, "fixed_order_cost": 790.0, "unit_shipping_cost": 15.35},
}


def calibrate_hubs_from_csv(csv_path: Path) -> tuple[dict, np.ndarray]:
    """Extract empirical daily demand, weekly seasonality, and shipping lead times."""
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip().lower().replace(" ", "_").replace("(", "").replace(")", "") for c in df.columns]

    date_col = next(c for c in df.columns if "order_date" in c)
    df["order_dt"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["order_dt", "order_item_quantity", "days_for_shipping_real"])
    df["hub"] = df["market"].map(MARKET_TO_HUB).fillna("WH_NorthAmerica")

    # Daily order_item_quantity per hub
    daily = df.groupby(["hub", df["order_dt"].dt.date])["order_item_quantity"].sum().reset_index()
    daily["dow"] = pd.to_datetime(daily["order_dt"]).dt.dayofweek
    dow_means = daily.groupby("dow")["order_item_quantity"].mean().reindex(range(7)).fillna(1.0)
    weekly_factor = (dow_means / dow_means.mean()).to_numpy()

    hubs = {}
    for hub_name, costs in HUB_COST_PARAMS.items():
        h_daily = daily[daily["hub"] == hub_name]["order_item_quantity"]
        h_raw = df[df["hub"] == hub_name]["days_for_shipping_real"]

        mean_d = float(h_daily.mean()) if len(h_daily) else 120.0
        std_d = float(max(h_daily.std(ddof=1), 5.0)) if len(h_daily) > 1 else 24.0
        lead_mean = float(np.clip(h_raw.mean(), 1.5, 8.0)) if len(h_raw) else 3.6
        lead_std = float(np.clip(h_raw.std(ddof=1), 0.4, 3.0)) if len(h_raw) > 1 else 1.2
        lead_sigma = float(np.sqrt(np.log(1.0 + (lead_std / lead_mean) ** 2)))

        hubs[hub_name] = {
            "mean_daily_demand": mean_d,
            "std_daily_demand": std_d,
            "base_lead_days": lead_mean,
            "lead_std_days": lead_std,
            "lead_sigma": lead_sigma,
            **costs,
        }
    return hubs, weekly_factor


SCENARIOS = {
    "S1_Baseline_sQ": {
        "label": "S1: Baseline Static (s, Q)",
        "demand_mult": 1.00,
        "lead_shift": 0.00,
        "lead_sigma_mult": 1.00,
        "z_service": 1.28,
        "express_share": 0.00,
        "hub_disruption": False,
        "expedite_cost_per_unit": 0.00,
    },
    "S2_Dynamic_SafetyStock": {
        "label": "S2: Dynamic Safety Stock (97.5% CSL)",
        "demand_mult": 1.00,
        "lead_shift": 0.00,
        "lead_sigma_mult": 1.00,
        "z_service": 1.96,
        "express_share": 0.00,
        "hub_disruption": False,
        "expedite_cost_per_unit": 0.00,
    },
    "S3_Peak_Demand_Surge": {
        "label": "S3: +20% Peak Demand Surge",
        "demand_mult": 1.20,
        "lead_shift": 0.40,
        "lead_sigma_mult": 1.15,
        "z_service": 1.65,
        "express_share": 0.15,
        "hub_disruption": False,
        "expedite_cost_per_unit": 4.20,
    },
    "S4_Europe_Hub_Disruption": {
        "label": "S4: WH_Europe Lead-Time Disruption",
        "demand_mult": 1.05,
        "lead_shift": 0.00,
        "lead_sigma_mult": 1.10,
        "z_service": 1.65,
        "express_share": 0.10,
        "hub_disruption": True,
        "expedite_cost_per_unit": 4.80,
    },
    "S5_Hybrid_Expedite_Resilient": {
        "label": "S5: Hybrid Safety + Express Routing",
        "demand_mult": 1.10,
        "lead_shift": -0.55,
        "lead_sigma_mult": 0.85,
        "z_service": 1.96,
        "express_share": 0.25,
        "hub_disruption": False,
        "expedite_cost_per_unit": 3.60,
    },
}


def run_scenario(scenario_key: str, cfg: dict, hubs: dict, weekly_factor: np.ndarray, seed_offset: int) -> pd.DataFrame:
    """Run N_REPS independent 90-day (s, Q) inventory simulations for one scenario."""
    rng = np.random.default_rng(RNG_SEED + seed_offset * 100)
    rows = []

    for rep in range(N_REPS):
        holding_total = stockout_total = transport_total = ordering_total = 0.0
        total_demand = total_fulfilled = total_stockout = weighted_lead = 0.0
        total_orders = on_time_orders = 0

        for hub_name, h in hubs.items():
            mu_d = h["mean_daily_demand"] * cfg["demand_mult"]
            sd_d = h["std_daily_demand"] * cfg["demand_mult"]
            lead_mean = h["base_lead_days"] + cfg["lead_shift"]
            lead_sigma = h["lead_sigma"] * cfg["lead_sigma_mult"]

            if cfg["hub_disruption"] and hub_name == "WH_Europe":
                lead_mean += 2.1
                lead_sigma *= 1.35

            lead_mean = max(1.2, lead_mean)
            sigma_dl = np.sqrt(lead_mean * (sd_d ** 2) + (mu_d ** 2) * (h["lead_std_days"] ** 2))
            safety_stock = cfg["z_service"] * sigma_dl
            reorder_point = mu_d * lead_mean + safety_stock
            order_qty = max(
                np.sqrt(2.0 * (mu_d * 30.0) * h["fixed_order_cost"] / (h["unit_holding_cost"] * 30.0)),
                4.5 * mu_d,
            )

            on_hand = reorder_point + 0.5 * order_qty
            pipeline = []

            for d in range(N_DAYS):
                # 1. Receive replenishment orders scheduled to arrive today
                arriving = sum(qty for arr_day, qty in pipeline if arr_day == d)
                pipeline = [(arr_day, qty) for arr_day, qty in pipeline if arr_day > d]
                on_hand += arriving

                # 2. Sample weekday-adjusted demand and fulfill available stock
                demand = max(0.0, float(rng.normal(mu_d * weekly_factor[d % 7], sd_d)))
                fulfilled = min(on_hand, demand)
                shortage = max(0.0, demand - on_hand)
                on_hand -= fulfilled

                total_demand += demand
                total_fulfilled += fulfilled
                total_stockout += shortage

                holding_total += on_hand * h["unit_holding_cost"]
                stockout_total += shortage * h["unit_stockout_cost"]
                express_units = fulfilled * cfg["express_share"]
                transport_total += fulfilled * h["unit_shipping_cost"] + express_units * cfg["expedite_cost_per_unit"]

                # 3. Trigger replenishment when inventory position hits reorder point
                inv_position = on_hand + sum(qty for _, qty in pipeline)
                if inv_position <= reorder_point:
                    log_mu = np.log(lead_mean) - 0.5 * (lead_sigma ** 2)
                    sampled_lead = float(np.clip(rng.lognormal(log_mu, lead_sigma), 1.0, 14.0))
                    pipeline.append((d + int(np.round(sampled_lead)), order_qty))
                    ordering_total += h["fixed_order_cost"]
                    total_orders += 1
                    weighted_lead += sampled_lead
                    if sampled_lead <= 4.0:
                        on_time_orders += 1

        total_cost = holding_total + stockout_total + transport_total + ordering_total
        rows.append({
            "scenario_key": scenario_key,
            "scenario_label": cfg["label"],
            "replication": rep + 1,
            "total_cost_usd": total_cost,
            "holding_cost_usd": holding_total,
            "stockout_cost_usd": stockout_total,
            "transport_cost_usd": transport_total,
            "ordering_cost_usd": ordering_total,
            "fill_rate_pct": 100.0 * total_fulfilled / max(total_demand, 1e-6),
            "avg_lead_days": weighted_lead / max(total_orders, 1),
            "on_time_pct": 100.0 * on_time_orders / max(total_orders, 1),
        })
    return pd.DataFrame(rows)


def main():
    print(f"Loading cleaned dataset: {DATA_PATH}")
    hubs, weekly_factor = calibrate_hubs_from_csv(DATA_PATH)
    for hname, hv in hubs.items():
        print(f"  {hname}: mean_demand={hv['mean_daily_demand']:.2f}/d, std={hv['std_daily_demand']:.2f}, mean_lead={hv['base_lead_days']:.2f}d")

    sim_df = pd.concat(
        [run_scenario(k, cfg, hubs, weekly_factor, i) for i, (k, cfg) in enumerate(SCENARIOS.items(), start=1)],
        ignore_index=True,
    )
    sim_df.to_csv(OUT_DIR / "simulation_replications.csv", index=False)

    summary_rows = []
    for skey, cfg in SCENARIOS.items():
        sub = sim_df[sim_df["scenario_key"] == skey]
        c = sub["total_cost_usd"]
        ci_half = 1.96 * c.std(ddof=1) / np.sqrt(N_REPS)
        summary_rows.append({
            "scenario_key": skey,
            "scenario_label": cfg["label"],
            "mean_total_cost": round(c.mean(), 2),
            "ci95_low": round(c.mean() - ci_half, 2),
            "ci95_high": round(c.mean() + ci_half, 2),
            "p95_total_cost": round(np.percentile(c, 95), 2),
            "mean_holding_cost": round(sub["holding_cost_usd"].mean(), 2),
            "mean_stockout_cost": round(sub["stockout_cost_usd"].mean(), 2),
            "mean_transport_cost": round(sub["transport_cost_usd"].mean(), 2),
            "mean_ordering_cost": round(sub["ordering_cost_usd"].mean(), 2),
            "mean_fill_rate_pct": round(sub["fill_rate_pct"].mean(), 2),
            "mean_lead_days": round(sub["avg_lead_days"].mean(), 2),
            "mean_on_time_pct": round(sub["on_time_pct"].mean(), 2),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "simulation_summary.csv", index=False)

    palette = ["#1E3A8A", "#0D9488", "#D97706", "#DC2626", "#4F46E5"]
    short_labels = ["S1\nBaseline", "S2\nDyn. SS", "S3\n+20% Surge", "S4\nEU Disrupt", "S5\nHybrid"]

    fig, ax = plt.subplots(figsize=(8.2, 4.3), dpi=220)
    for (skey, cfg), color in zip(SCENARIOS.items(), palette):
        vals = sim_df[sim_df["scenario_key"] == skey]["total_cost_usd"] / 1000.0
        ax.hist(vals, bins=28, density=True, alpha=0.35, color=color, label=cfg["label"])
    ax.set_title("90-Day Total Supply Chain Cost Distribution (Empirical DataCo Calibration)", fontweight="bold")
    ax.set_xlabel("Total Network Cost ($ Thousands)")
    ax.set_ylabel("Probability Density")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    c1 = OUT_DIR / "chart1_cost_distributions.png"
    fig.savefig(c1, dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.3), dpi=220)
    x = np.arange(len(short_labels))
    t_c = summary_df["mean_transport_cost"] / 1000.0
    h_c = summary_df["mean_holding_cost"] / 1000.0
    s_c = summary_df["mean_stockout_cost"] / 1000.0
    o_c = summary_df["mean_ordering_cost"] / 1000.0
    ax.bar(x, t_c, label="Transport & Expedite", color="#1E40AF")
    ax.bar(x, h_c, bottom=t_c, label="Inventory Holding", color="#0D9488")
    ax.bar(x, s_c, bottom=t_c + h_c, label="Stockout Penalty", color="#DC2626")
    ax.bar(x, o_c, bottom=t_c + h_c + s_c, label="Fixed Replenishment", color="#F59E0B")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylabel("Mean 90-Day Cost ($ Thousands)")
    ax.set_title("Mean Cost Component Breakdown Across Operational Scenarios", fontweight="bold")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    c2 = OUT_DIR / "chart2_cost_breakdown.png"
    fig.savefig(c2, dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.1), dpi=220)
    for (_, row), color, lbl in zip(summary_df.iterrows(), palette, short_labels):
        ax.scatter(row["mean_fill_rate_pct"], row["mean_total_cost"] / 1000.0, s=180, color=color, edgecolors="white")
        ax.annotate(
            lbl.replace("\n", " "),
            (row["mean_fill_rate_pct"], row["mean_total_cost"] / 1000.0),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
    ax.set_title("Cost vs. Demand Fill Rate Trade-Off Frontier", fontweight="bold")
    ax.set_xlabel("Mean Demand Fill Rate (%)")
    ax.set_ylabel("Mean 90-Day Cost ($ Thousands)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    c3 = OUT_DIR / "chart3_cost_vs_fillrate.png"
    fig.savefig(c3, dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.1), dpi=220)
    ax.bar(short_labels, summary_df["mean_on_time_pct"], color=palette, width=0.55)
    ax.axhline(85.0, color="#111827", linestyle="--", label="85% On-Time SLA Target")
    ax.set_ylim(0, 108)
    ax.set_ylabel("On-Time Delivery (<= 4.0 Days, %)")
    ax.set_title("Replenishment Lead Time and <= 4-Day On-Time Performance", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    c4 = OUT_DIR / "chart4_leadtime_sla.png"
    fig.savefig(c4, dpi=220)
    plt.close(fig)

    doc = Document()
    h1 = doc.add_heading("Week 5 Report: Empirical Monte Carlo Logistics Simulation", level=1)
    h1.runs[0].font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
    doc.add_paragraph(
        "Calibrated directly from data/dataco_cleaned.csv across 3 regional hubs "
        "(WH_NorthAmerica, WH_Europe, WH_AsiaPacific), 90 simulated days, 1,000 replications x 5 scenarios."
    )
    tbl = doc.add_table(rows=len(summary_df) + 1, cols=6)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cols = ["Scenario", "Mean Cost ($)", "95% CI ($)", "P95 ($)", "Fill Rate (%)", "OTD <=4d (%)"]
    for j, col in enumerate(cols):
        tbl.rows[0].cells[j].text = col
        tbl.rows[0].cells[j].paragraphs[0].runs[0].bold = True
    for i, r in summary_df.iterrows():
        vals = [
            r["scenario_key"],
            f"${r['mean_total_cost']:,.2f}",
            f"[{r['ci95_low']:,.0f}, {r['ci95_high']:,.0f}]",
            f"${r['p95_total_cost']:,.2f}",
            f"{r['mean_fill_rate_pct']:.2f}%",
            f"{r['mean_on_time_pct']:.2f}%",
        ]
        for j, v in enumerate(vals):
            tbl.rows[i + 1].cells[j].text = v

    for img_path in [c1, c2, c3, c4]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(img_path), width=Inches(6.3))

    doc.save(REPORT_PATH)
    print(f"\nDONE! Saved report -> {REPORT_PATH}")
    print(summary_df[["scenario_key", "mean_total_cost", "mean_fill_rate_pct", "mean_on_time_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
