"""Full 93-instance 2E-CVRP benchmark harness for BW-2EVRP-PRISM:
  Part A: Controlled equal-time 1T 4-arm ablation (seed=42, 93 instances x 4 arms = 372 certs)
  Part B: Deep 24T cooperative multi-island push (seed=42, 93 instances = 93 certs)

All 465 `.2evrp.sol` certificates are persisted under `results/certs/` and
independently verified by zero-trust `verify_2evrp.py` (0 violations permitted).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
CERTS_DIR = RESULTS_DIR / "certs"
SOLVER_EXE = BASE_DIR / "bw_2evrp_prism.exe"

sys.path.insert(0, str(BASE_DIR))
import verify_2evrp  # noqa: E402

MODES_1T = [
    "greedy_nearest_sat_cw",
    "decoupled_l2_only",
    "hgs_2evrp_nol1exact_nosisrs",
    "prism",
]


def budget_1t(n_cust: int) -> float:
    return 0.5 if n_cust <= 35 else 1.0


def budget_24t(n_cust: int) -> float:
    if n_cust <= 25:
        return 1.0
    if n_cust <= 35:
        return 1.5
    return 2.5


def run_one(entry: dict, mode: str, tlim: float, threads: int, seed: int, out_tag: str) -> dict:
    inst_id = entry["id"]
    inst_path = BASE_DIR / entry["blind_path"]
    sol_dir = CERTS_DIR / out_tag
    sol_dir.mkdir(parents=True, exist_ok=True)
    sol_path = sol_dir / f"{inst_id}.2evrp.sol"

    t0 = time.perf_counter()
    cmd = [
        str(SOLVER_EXE),
        "--instance", str(inst_path),
        "--mode", mode,
        "--time", f"{tlim:.2f}",
        "--seed", str(seed),
        "--threads", str(threads),
        "--sol", str(sol_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Solver failed on {inst_id} mode={mode} rc={proc.returncode}\n"
            f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )

    vr = verify_2evrp.verify_solution_file(inst_path, sol_path)
    if not vr.ok:
        raise RuntimeError(f"Zero-trust verifier FAILED on {inst_id} ({out_tag}): {vr.reason}")

    bks = float(entry["bks"])
    tol = 0.015  # Hemmelmayr (2012) Tables 6-8 reported to 0.01 precision
    gap_pct = 100.0 * (vr.recomputed_cost - bks) / bks
    matched_or_better = vr.recomputed_cost <= bks + tol
    beat_2012_ref = vr.recomputed_cost < bks - tol

    return {
        "id": inst_id,
        "family": entry["family"],
        "n_cust": entry["n_cust"],
        "n_sat": entry["n_sat"],
        "bks_2012": bks,
        "opt_flag_2012": bool(entry["opt_flag_2012"]),
        "mode": out_tag,
        "cost": round(vr.recomputed_cost, 6),
        "l1_cost": round(vr.l1_cost, 6),
        "l2_cost": round(vr.l2_cost, 6),
        "handling_cost": round(vr.handling_cost, 6),
        "n_l1_routes": vr.n_l1_routes,
        "n_l2_routes": vr.n_l2_routes,
        "sat_demands": vr.sat_demands,
        "open_sats": sum(1 for d in vr.sat_demands if d > 0),
        "gap_pct": round(gap_pct, 6),
        "matched_bks": matched_or_better,
        "beat_2012_ref": beat_2012_ref,
        "verified": True,
        "wall_s": round(wall, 3),
        "budget_s": tlim,
        "threads": threads,
        "cert_relpath": f"results/certs/{out_tag}/{inst_id}.2evrp.sol",
    }


def summarize_arm(rows: list[dict]) -> dict:
    gaps = [r["gap_pct"] for r in rows]
    gs = sorted(gaps)
    n = len(gaps)
    med = gs[n // 2] if n % 2 == 1 else 0.5 * (gs[n // 2 - 1] + gs[n // 2])
    by_fam = {}
    for fam in ("Set2", "Set3", "Set4"):
        sub = [r for r in rows if r["family"] == fam]
        fg = [r["gap_pct"] for r in sub]
        by_fam[fam] = {
            "count": len(sub),
            "mean_gap_pct": round(sum(fg) / len(fg), 4),
            "bks_matched": sum(1 for r in sub if r["matched_bks"]),
            "beat_2012_ref": sum(1 for r in sub if r["beat_2012_ref"]),
        }
    return {
        "count": n,
        "mean_gap_pct": round(sum(gaps) / n, 4),
        "median_gap_pct": round(med, 4),
        "min_gap_pct": round(min(gaps), 4),
        "max_gap_pct": round(max(gaps), 4),
        "bks_matched": sum(1 for r in rows if r["matched_bks"]),
        "beat_2012_ref": sum(1 for r in rows if r["beat_2012_ref"]),
        "verified_count": sum(1 for r in rows if r["verified"]),
        "by_family": by_fam,
    }


def main() -> None:
    seed = 42
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    registry: list[dict] = json.loads((DATA_DIR / "two_echelon_registry.json").read_text(encoding="utf-8"))
    print(f"Loaded {len(registry)} official 2E-CVRP instances. Starting Part A (1T 4-arm ablation)...", flush=True)

    # Part A: Controlled 1T 4-arm ablation across 12 workers (each solver strictly --threads 1)
    t_a0 = time.perf_counter()
    ablation_rows: dict[str, dict[str, dict]] = {m: {} for m in MODES_1T}
    jobs = [(e, m, budget_1t(e["n_cust"])) for e in registry for m in MODES_1T]

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(run_one, e, m, tlim, 1, seed, m): (e["id"], m) for (e, m, tlim) in jobs}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            ablation_rows[res["mode"]][res["id"]] = res
            done += 1
            if done % 93 == 0 or done == len(jobs):
                print(f"  [Part A] {done}/{len(jobs)} verified ({time.perf_counter() - t_a0:.1f}s)", flush=True)

    ablation_ordered = {m: [ablation_rows[m][e["id"]] for e in registry] for m in MODES_1T}
    ablation_summary = {m: summarize_arm(ablation_ordered[m]) for m in MODES_1T}

    prism_costs = [r["cost"] for r in ablation_ordered["prism"]]
    wilcoxon_tests = {}
    for base in MODES_1T[:-1]:
        base_costs = [r["cost"] for r in ablation_ordered[base]]
        diffs = [b - p for b, p in zip(base_costs, prism_costs)]
        wins = sum(1 for d in diffs if d > 1e-6)
        ties = sum(1 for d in diffs if abs(d) <= 1e-6)
        losses = sum(1 for d in diffs if d < -1e-6)
        nz = [d for d in diffs if abs(d) > 1e-9]
        stat, pval = stats.wilcoxon(nz, alternative="two-sided") if nz else (0.0, 1.0)
        wilcoxon_tests[f"prism_vs_{base}"] = {
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "wilcoxon_stat": float(stat),
            "p_value": float(pval),
            "significant_001": bool(pval < 0.01),
        }

    print("\n=== Part A: Controlled Equal-Time 1T 4-Arm Ablation (93 instances) ===", flush=True)
    for m in MODES_1T:
        s = ablation_summary[m]
        print(
            f"  {m:30s} mean_gap={s['mean_gap_pct']:+7.4f}% med={s['median_gap_pct']:+7.4f}% "
            f"BKS={s['bks_matched']:2d}/{s['count']} "
            f"[S2:{s['by_family']['Set2']['bks_matched']}/21 "
            f"S3:{s['by_family']['Set3']['bks_matched']}/18 "
            f"S4:{s['by_family']['Set4']['bks_matched']}/54]",
            flush=True,
        )
    for k, w in wilcoxon_tests.items():
        print(f"  Wilcoxon {k:40s}: {w['wins']}W-{w['ties']}T-{w['losses']}L  p={w['p_value']:.3e}", flush=True)

    # Part B: Deep 24T cooperative multi-island push
    print("\nStarting Part B: Deep 24T BW-2EVRP-PRISM push across all 93 2E-CVRP instances...", flush=True)
    t_b0 = time.perf_counter()
    prism_24t_rows: list[dict] = []
    for idx, entry in enumerate(registry, start=1):
        tlim = budget_24t(entry["n_cust"])
        res = run_one(entry, "prism", tlim, 24, seed, "prism_24t")
        prism_24t_rows.append(res)
        if idx % 15 == 0 or idx == len(registry) or not res["matched_bks"] or res["beat_2012_ref"]:
            flag = "IMP-2012" if res["beat_2012_ref"] else ("BKS" if res["matched_bks"] else f"{res['gap_pct']:+.3f}%")
            print(
                f"  [{idx:2d}/{len(registry)}] {res['id']:28s} cost={res['cost']:8.2f} "
                f"ref12={res['bks_2012']:8.2f} ({flag}) L1={res['n_l1_routes']} L2={res['n_l2_routes']} "
                f"sats={res['open_sats']}/{res['n_sat']} ({res['wall_s']:.1f}s)",
                flush=True,
            )

    summary_24t = summarize_arm(prism_24t_rows)
    print(f"\n=== Part B: Deep 24T BW-2EVRP-PRISM Summary ({time.perf_counter() - t_b0:.1f}s) ===", flush=True)
    print(
        f"  prism_24t: mean_gap={summary_24t['mean_gap_pct']:+.4f}% med={summary_24t['median_gap_pct']:+.4f}% "
        f"min={summary_24t['min_gap_pct']:+.4f}% max={summary_24t['max_gap_pct']:+.4f}% "
        f"BKS={summary_24t['bks_matched']}/{summary_24t['count']} (beat_2012={summary_24t['beat_2012_ref']})",
        flush=True,
    )
    for fam in ("Set2", "Set3", "Set4"):
        fs = summary_24t["by_family"][fam]
        print(
            f"    {fam:5s}: BKS={fs['bks_matched']:2d}/{fs['count']:2d} "
            f"mean_gap={fs['mean_gap_pct']:+.4f}% (beat_2012={fs['beat_2012_ref']})",
            flush=True,
        )

    out_payload = {
        "benchmark": "Official 2E-CVRP 93-Instance Canonical Suite (Perboli Set 2 [21] + Set 3 [18] + Crainic Set 4 [54])",
        "seed": seed,
        "total_instances": len(registry),
        "total_verified_certificates": len(registry) * (len(MODES_1T) + 1),
        "part_a_1t_schedule": {"n<=35": 0.5, "n>35": 1.0},
        "part_b_24t_schedule": {"n<=25": 1.0, "26<=n<=35": 1.5, "n>35": 2.5},
        "part_a_ablation_summary": ablation_summary,
        "part_a_wilcoxon_tests": wilcoxon_tests,
        "part_b_24t_summary": summary_24t,
        "part_a_ablation_per_instance": ablation_ordered,
        "part_b_24t_per_instance": prism_24t_rows,
    }
    out_path = RESULTS_DIR / "two_echelon_93_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSaved full results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
