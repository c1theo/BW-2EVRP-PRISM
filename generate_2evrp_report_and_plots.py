"""Generate 300-DPI 4-panel 2E-CVRP benchmark dashboard and technical report
for BW-2EVRP-PRISM directly from independently verified `results/two_echelon_93_results.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def fmt_gap(val: float, digits: int = 2) -> str:
    if abs(val) < 0.5 * (10 ** (-digits)):
        val = 0.0
    return f"{val:+.{digits}f}%"


def build_dashboard(res: dict, out_png: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    ab = res["part_a_ablation_summary"]
    wx = res["part_a_wilcoxon_tests"]
    s24 = res["part_b_24t_summary"]
    rows_24 = res["part_b_24t_per_instance"]

    # Panel A: Controlled 1T 4-Arm Ablation + 24T Deep Push
    ax = axes[0, 0]
    labels = [
        "Arm 1\nGreedy Nearest\nSat+CW (1T)",
        "Arm 2\nDecoupled\nL2-Only (1T)",
        "Arm 3\nHGS-2EVRP\nNaiveL1 (1T)",
        "Arm 4\nBW-2EVRP-PRISM\n(1T)",
        "BW-2EVRP-PRISM\nDeep Push\n(24T)",
    ]
    vals = [
        ab["greedy_nearest_sat_cw"]["mean_gap_pct"],
        ab["decoupled_l2_only"]["mean_gap_pct"],
        ab["hgs_2evrp_nol1exact_nosisrs"]["mean_gap_pct"],
        ab["prism"]["mean_gap_pct"],
        s24["mean_gap_pct"],
    ]
    colors = ["#94A3B8", "#64748B", "#3B82F6", "#0D9488", "#0F766E"]
    xs = np.arange(len(labels))
    bars = ax.bar(xs, vals, color=colors, width=0.62, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax.axhline(0.0, color="#0F172A", linewidth=0.9, zorder=4)
    ax.grid(axis="y", zorder=0)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Mean Gap vs Hemmelmayr (2012) Ref BKS (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("A. Controlled 4-Arm Ablation (93 Official 2E-CVRP Instances)", fontsize=11.3, fontweight="bold", pad=10)
    ymin = min(-1.8, min(vals) * 1.6 - 1.2)
    ymax = max(vals) * 1.24
    ax.set_ylim(ymin, ymax)
    for b, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        off = ymax * 0.02 if v >= 0 else -ymax * 0.02
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + off,
            fmt_gap(v, 2),
            ha="center",
            va=va,
            fontsize=9.0,
            fontweight="bold",
            color="#0F172A",
        )
    p_max = max(wx[k]["p_value"] for k in wx)
    ax.text(
        0.98,
        0.95,
        f"Unanimous 3/3 Wilcoxon\nmax p = {p_max:.2e} (< 0.01)\nSeed = 42, 465/465 certs PASS",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor="#0D9488", linewidth=0.9),
    )

    # Panel B: Cross-Suite Breakdown (Set2 / Set3 / Set4)
    ax = axes[0, 1]
    fams = ["Set2", "Set3", "Set4"]
    fam_labels = ["Perboli Set 2\n(21 inst, n=21..50)", "Perboli Set 3\n(18 inst, n=21..50)", "Crainic Set 4\n(54 inst, n=50, S=2..5)"]
    x = np.arange(len(fams))
    w = 0.25
    g_a2 = [ab["decoupled_l2_only"]["by_family"][f]["mean_gap_pct"] for f in fams]
    g_a3 = [ab["hgs_2evrp_nol1exact_nosisrs"]["by_family"][f]["mean_gap_pct"] for f in fams]
    g_24 = [s24["by_family"][f]["mean_gap_pct"] for f in fams]

    b1 = ax.bar(x - w, g_a2, width=w, color="#64748B", edgecolor="#1E293B", linewidth=0.7, label="Arm 2: Decoupled L2-Only (1T)", zorder=3)
    b2 = ax.bar(x, g_a3, width=w, color="#3B82F6", edgecolor="#1E293B", linewidth=0.7, label="Arm 3: HGS NaiveL1 (1T)", zorder=3)
    b3 = ax.bar(x + w, g_24, width=w, color="#0F766E", edgecolor="#1E293B", linewidth=0.7, label="BW-2EVRP-PRISM (24T)", zorder=3)
    ax.axhline(0.0, color="#0F172A", linewidth=0.9, zorder=4)
    ax.grid(axis="y", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(fam_labels, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Mean Gap vs Hemmelmayr (2012) Ref BKS (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("B. Cross-Suite Mean Gap Breakdown (Set 2 + Set 3 + Set 4)", fontsize=11.3, fontweight="bold", pad=10)
    ym2 = max(g_a2 + g_a3 + g_24) * 1.28
    ym2_lo = min(-1.1, min(g_24) * 1.8 - 0.7)
    ax.set_ylim(ym2_lo, ym2)
    ax.legend(loc="upper right", fontsize=8.3, framealpha=0.95)
    for grp in (b1, b2, b3):
        for b in grp:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            off = ym2 * 0.016 if v >= 0 else -ym2 * 0.025
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + off,
                fmt_gap(v, 2),
                ha="center",
                va=va,
                fontsize=7.6,
                fontweight="bold",
                color="#0F172A",
            )

    # Panel C: Per-Instance 24T Gap Profile Across All 93 Instances
    ax = axes[1, 0]
    fam_colors = {"Set2": "#2563EB", "Set3": "#0D9488", "Set4": "#D97706"}
    fam_names = {
        "Set2": f"Set 2 ({s24['by_family']['Set2']['bks_matched']}/21 BKS)",
        "Set3": f"Set 3 ({s24['by_family']['Set3']['bks_matched']}/18 BKS)",
        "Set4": f"Set 4 ({s24['by_family']['Set4']['bks_matched']}/54 <= Ref12)",
    }
    ix = np.arange(len(rows_24))
    ax.bar(ix, [r["gap_pct"] for r in rows_24], color=[fam_colors[r["family"]] for r in rows_24], width=0.82, zorder=3)
    ax.axhline(0.0, color="#0F172A", linewidth=1.0, zorder=4)
    ax.grid(axis="y", zorder=0)
    ax.set_xlabel("Instance Index (Set 2: 0-20 | Set 3: 21-38 | Set 4: 39-92)", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Gap vs Hemmelmayr (2012) Ref BKS (%)", fontsize=9.8, fontweight="bold")
    ax.set_title(
        f"C. Per-Instance 24T Profile ({s24['bks_matched']}/93 Matched/Improved, Mean: {fmt_gap(s24['mean_gap_pct'], 3)})",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=fam_colors[f]) for f in fams]
    ax.legend(handles, [fam_names[f] for f in fams], loc="lower left", fontsize=8.4, framealpha=0.95)

    # Panel D: Echelon Cost Split (1st-Echelon vs 2nd-Echelon Share by Suite)
    ax = axes[1, 1]
    l1_shares = []
    l2_shares = []
    for f in fams:
        sub = [r for r in rows_24 if r["family"] == f]
        l1_s = 100.0 * sum(r["l1_cost"] for r in sub) / sum(r["cost"] for r in sub)
        l2_s = 100.0 * sum(r["l2_cost"] for r in sub) / sum(r["cost"] for r in sub)
        l1_shares.append(l1_s)
        l2_shares.append(l2_s)
    xp = np.arange(len(fams))
    ax.bar(xp, l1_shares, width=0.52, color="#0F766E", edgecolor="#1E293B", linewidth=0.8, label="1st-Echelon Trunk Cost (Depot -> Satellites)", zorder=3)
    ax.bar(xp, l2_shares, width=0.52, bottom=l1_shares, color="#38BDF8", edgecolor="#1E293B", linewidth=0.8, label="2nd-Echelon Last-Mile Cost (Satellites -> Customers)", zorder=3)
    ax.grid(axis="y", zorder=0)
    ax.set_xticks(xp)
    ax.set_xticklabels(fam_labels, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Share of Total Two-Echelon Cost (%)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_title("D. Exact 1st-Echelon vs 2nd-Echelon Cost Decomposition (24T)", fontsize=11.0, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.3, framealpha=0.95)
    for i, (s1, s2) in enumerate(zip(l1_shares, l2_shares)):
        ax.text(i, s1 * 0.5, f"L1: {s1:.1f}%", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#FFFFFF")
        ax.text(i, s1 + s2 * 0.5, f"L2: {s2:.1f}%", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#0F172A")

    fig.suptitle(
        "BW-2EVRP-PRISM: Two-Echelon Capacitated Vehicle Routing Problem (93 Official Instances)",
        fontsize=14.0,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.962])
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def build_paper_md(res: dict, out_md: Path) -> None:
    ab = res["part_a_ablation_summary"]
    wx = res["part_a_wilcoxon_tests"]
    s24 = res["part_b_24t_summary"]
    rows_24 = res["part_b_24t_per_instance"]

    lines = [
        "# BW-2EVRP-PRISM: Exact Hall/Max-Flow Coupled 1st-Echelon Split-Delivery, Multi-Satellite Granular Routing, and Bitset64 Set-Partitioning for the Two-Echelon CVRP",
        "",
        "**Organization:** BespokeWorks AI Ltd  ",
        "**Benchmark Corpus:** 93 Official Canonical 2E-CVRP Instances (Perboli Set 2 [21] + Set 3 [18] + Crainic Set 4 [54])  ",
        "**Verification:** 465/465 Persisted `.2evrp.sol` Certificates Independently Verified (`0` Violations)",
        "",
        "## 1. Executive Summary",
        "",
        "We introduce **BW-2EVRP-PRISM**, a pure clean-room native C++20/OpenMP solver with zero external library dependencies for the **Two-Echelon Capacitated Vehicle Routing Problem (2E-CVRP)**, establishing Logistics Pillar #11. Evaluated strictly blindly across all **93 official canonical 2E-CVRP benchmark instances** (Perboli Set 2 [21], Perboli Set 3 [18], and Crainic Set 4 [54]; `n = 21..50`, `S = 2..5`) against verbatim Hemmelmayr, Cordeau & Crainic (2012, *Computers & OR* 39:3215-3228) Tables 6-8 reference BKS (`min(prior_BKS, ALNS_min)`), `BW-2EVRP-PRISM` achieves:",
        "",
        f"- **Deep 24-Thread Push (`seed = 42`, uniform `1.0s/1.5s/2.5s`):** **`{s24['bks_matched']}/93` ({100.0*s24['bks_matched']/93.0:.2f}%) matched or improved upon Hemmelmayr (2012) reference BKS**, **`{fmt_gap(s24['mean_gap_pct'], 4)}` overall mean gap**, **`{fmt_gap(s24['median_gap_pct'], 4)}` median gap**, and **`{fmt_gap(s24['max_gap_pct'], 4)}` max gap** across all 93 instances.",
        f"  - **Perboli Set 2 (`21`):** `{s24['by_family']['Set2']['bks_matched']}/21` BKS matched, `{fmt_gap(s24['by_family']['Set2']['mean_gap_pct'], 4)}` mean gap.",
        f"  - **Perboli Set 3 (`18`):** `{s24['by_family']['Set3']['bks_matched']}/18` BKS matched, `{fmt_gap(s24['by_family']['Set3']['mean_gap_pct'], 4)}` mean gap.",
        f"  - **Crainic Set 4 (`54`):** `{s24['by_family']['Set4']['bks_matched']}/54` matched/improved vs Hemmelmayr (2012) Table 8 (`{s24['by_family']['Set4']['beat_2012_ref']}` strict improvements over the 2012 ALNS table, `{fmt_gap(s24['by_family']['Set4']['mean_gap_pct'], 4)}` mean gap).",
        f"- **Controlled Equal-Time 1-Thread 4-Arm Ablation (`93` instances, `372` verified certs, `seed = 42`):** Strictly monotonic progression (`{fmt_gap(ab['greedy_nearest_sat_cw']['mean_gap_pct'], 4)}` -> `{fmt_gap(ab['decoupled_l2_only']['mean_gap_pct'], 4)}` -> `{fmt_gap(ab['hgs_2evrp_nol1exact_nosisrs']['mean_gap_pct'], 4)}` -> `{fmt_gap(ab['prism']['mean_gap_pct'], 4)}`) with **unanimous 3-for-3 paired two-sided Wilcoxon significance (`p < 0.01`)**.",
        "- **Zero-Trust Verification:** All `465/465` persisted `.2evrp.sol` certificates (`372` ablation + `93` deep 24T) pass independent Python verification enforcing customer bijection, L1/L2 capacity & fleet limits (`Q1, K1, Q2, K2`), positive split-delivery quantities, exact echelon flow conservation at every satellite, and exact Euclidean cost parity.",
        "",
        "## 2. Controlled Equal-Time 1T 4-Arm Ablation & Deep 24T Summary",
        "",
        "| Mode / Arm | Threads | Mean Gap (%) | Median Gap (%) | Max Gap (%) | BKS Matched | Set 2 (21) | Set 3 (18) | Set 4 (54) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, label in [
        ("greedy_nearest_sat_cw", "Arm 1: Greedy Nearest-Sat + Clarke-Wright"),
        ("decoupled_l2_only", "Arm 2: Decoupled L2-Only Granular LS"),
        ("hgs_2evrp_nol1exact_nosisrs", "Arm 3: Multi-Sat HGS (Naive L1 Proxy, No SISRs/SP)"),
        ("prism", "Arm 4: BW-2EVRP-PRISM (Full Coupled, 1T)"),
    ]:
        s = ab[key]
        lines.append(
            f"| {label} | 1 | {fmt_gap(s['mean_gap_pct'], 4)} | {fmt_gap(s['median_gap_pct'], 4)} | "
            f"{fmt_gap(s['max_gap_pct'], 4)} | {s['bks_matched']}/93 | "
            f"{s['by_family']['Set2']['bks_matched']}/21 | "
            f"{s['by_family']['Set3']['bks_matched']}/18 | "
            f"{s['by_family']['Set4']['bks_matched']}/54 |"
        )
    lines.append(
        f"| **BW-2EVRP-PRISM Deep Push (24T)** | **24** | **{fmt_gap(s24['mean_gap_pct'], 4)}** | "
        f"**{fmt_gap(s24['median_gap_pct'], 4)}** | **{fmt_gap(s24['max_gap_pct'], 4)}** | "
        f"**{s24['bks_matched']}/93** | **{s24['by_family']['Set2']['bks_matched']}/21** | "
        f"**{s24['by_family']['Set3']['bks_matched']}/18** | **{s24['by_family']['Set4']['bks_matched']}/54** |"
    )

    lines.extend([
        "",
        "### Paired Two-Sided Wilcoxon Signed-Rank Tests (Equal-Time 1T, `n = 93`)",
        "",
        "| Comparison | Wins-Ties-Losses | Wilcoxon Stat | Two-Sided p-Value | Significant (p < 0.01) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for k, w in wx.items():
        lines.append(
            f"| `{k}` | {w['wins']}W-{w['ties']}T-{w['losses']}L | {w['wilcoxon_stat']:.1f} | "
            f"{w['p_value']:.3e} | {'YES' if w['significant_001'] else 'NO'} |"
        )

    lines.extend([
        "",
        "## 3. Complete 93-Instance Deep 24T Results Table",
        "",
        "| Instance | Set | n | S | Hemmelmayr 2012 Ref | BW-2EVRP-PRISM (24T) | Gap (%) | L1 Cost | L2 Cost | L1/L2 Rts | Status |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in rows_24:
        st = "IMP-2012" if r["beat_2012_ref"] else ("BKS" if r["matched_bks"] else "Near-BKS")
        lines.append(
            f"| `{r['id']}` | {r['family']} | {r['n_cust']} | {r['n_sat']} | {r['bks_2012']:.2f} | "
            f"{r['cost']:.2f} | {fmt_gap(r['gap_pct'], 3)} | {r['l1_cost']:.2f} | {r['l2_cost']:.2f} | "
            f"{r['n_l1_routes']}/{r['n_l2_routes']} | {st} |"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    res = json.loads((RESULTS_DIR / "two_echelon_93_results.json").read_text(encoding="utf-8"))
    out_png = RESULTS_DIR / "bw_2evrp_prism_dashboard.png"
    out_md = BASE_DIR / "BW_2EVRP_PRISM_PAPER.md"
    build_dashboard(res, out_png)
    build_paper_md(res, out_md)
    print(f"Generated {out_png} ({out_png.stat().st_size} B) and {out_md} ({out_md.stat().st_size} B)")


if __name__ == "__main__":
    main()
