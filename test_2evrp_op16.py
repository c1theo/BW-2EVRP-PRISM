"""Hostile OP-16 verification suite for BW-2EVRP-PRISM (Two-Echelon CVRP).

Uses strictly generic hygiene checks, pathlib.Path(__file__).resolve().parent (zero local paths),
independent zero-trust certificate replay of all 465 persisted `.2evrp.sol` files,
12 hostile negative controls, live -Wall -Wextra -Werror compile + --self-test,
and exact Wilcoxon replay.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
SOLVER_SRC = BASE_DIR / "bw_2evrp_prism.cpp"

sys.path.insert(0, str(BASE_DIR))
import verify_2evrp  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_manifest_sha256_and_blind_instances() -> None:
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    registry = json.loads((DATA_DIR / "two_echelon_registry.json").read_text(encoding="utf-8"))
    assert len(registry) == 93, f"Expected 93 official 2E-CVRP instances, got {len(registry)}"
    assert len(manifest) >= 93 * 2 + 1

    for rel, expected in manifest.items():
        fpath = DATA_DIR / rel
        assert fpath.exists(), f"Missing manifest file: {rel}"
        assert sha256_file(fpath) == expected, f"SHA-256 mismatch on {rel}"

    forbidden = re.compile(r"\b(BKS|OPTIMAL|REFERENCE|TARGET_COST)\b", re.IGNORECASE)
    for entry in registry:
        bp = BASE_DIR / entry["blind_path"]
        assert not forbidden.search(bp.read_text(encoding="utf-8")), f"Leakage token in {bp.name}"


def test_verifier_twelve_hostile_negative_controls() -> None:
    inst_p = DATA_DIR / "blind" / "Set2_E-n22-k4-s6-17.2evrp"
    sol_p = RESULTS_DIR / "certs" / "prism_24t" / "Set2_E-n22-k4-s6-17.2evrp.sol"
    inst = verify_2evrp.parse_2evrp_instance(inst_p)
    good_text = sol_p.read_text(encoding="utf-8")
    good = verify_2evrp.verify_solution_text(inst, good_text)
    assert good.ok, f"Baseline cert failed: {good.reason}"

    l1_lines = [ln for ln in good_text.splitlines() if ln.startswith("L1Route #")]
    l2_lines = [ln for ln in good_text.splitlines() if ln.startswith("L2Route #")]
    assert len(l1_lines) >= 1 and len(l2_lines) >= 2

    def make_sol(r1: list[str], r2: list[str], cost_v: float) -> str:
        return "\n".join(r1 + r2 + [f"Cost {cost_v:.6f}"]) + "\n"

    # 1. L2 vehicle capacity overflow (merge all customers onto one L2 route)
    all_c = " ".join(str(c) for c in range(1, inst.n_cust + 1))
    t1 = verify_2evrp.verify_solution_text(inst, make_sol(l1_lines, [f"L2Route #1 [Sat 1]: {all_c}"], good.recomputed_cost))
    assert not t1.ok and "l2route" in t1.reason.lower() and "capacity" in t1.reason.lower()

    # 2. L2 fleet limit violation (K2 + 1 routes)
    extra_l2 = list(l2_lines) + [f"L2Route #{len(l2_lines)+1} [Sat 1]: 1"]
    t2 = verify_2evrp.verify_solution_text(inst, make_sol(l1_lines, extra_l2, good.recomputed_cost))
    assert not t2.ok and "l2 fleet" in t2.reason.lower()

    # 3. L1 fleet limit violation (K1 + 1 routes)
    extra_l1 = [f"L1Route #{k+1}: 1(100)" for k in range(inst.l1_fleet + 1)]
    t3 = verify_2evrp.verify_solution_text(inst, make_sol(extra_l1, l2_lines, good.recomputed_cost))
    assert not t3.ok and "l1 fleet" in t3.reason.lower()

    # 4. L1 vehicle capacity overflow (> Q1)
    t4 = verify_2evrp.verify_solution_text(inst, make_sol([f"L1Route #1: 1({inst.l1_cap + 100})"], l2_lines, good.recomputed_cost))
    assert not t4.ok and "l1route" in t4.reason.lower() and "capacity" in t4.reason.lower()

    # 5. Echelon flow conservation mismatch at satellite (deliver wrong qty to sat)
    bad_l1 = list(l1_lines)
    bad_l1[0] = re.sub(r"\((\d+)\)", lambda m: f"({max(1, int(m.group(1)) - 10)})", bad_l1[0], count=1)
    t5 = verify_2evrp.verify_solution_text(inst, make_sol(bad_l1, l2_lines, good.recomputed_cost))
    assert not t5.ok and "flow conservation" in t5.reason.lower()

    # 6. Non-positive L1 delivery quantity 0
    zero_l1 = list(l1_lines)
    zero_l1[0] = re.sub(r"\((\d+)\)", "(0)", zero_l1[0], count=1)
    t6 = verify_2evrp.verify_solution_text(inst, make_sol(zero_l1, l2_lines, good.recomputed_cost))
    assert not t6.ok and "non-positive" in t6.reason.lower()

    # 7. Duplicate customer visit
    first_c = l2_lines[0].split(":", 1)[1].strip().split()[0]
    dup_l2 = list(l2_lines)
    # Replace last customer of route 2 with first_c so K2 & Q2 stay fine but duplicate fires
    lhs2, rhs2 = dup_l2[1].split(":", 1)
    toks2 = rhs2.strip().split()
    toks2[0] = first_c
    dup_l2[1] = f"{lhs2}: {' '.join(toks2)}"
    t7 = verify_2evrp.verify_solution_text(inst, make_sol(l1_lines, dup_l2, good.recomputed_cost))
    assert not t7.ok and "duplicate" in t7.reason.lower()

    # 8. Missing customer omission
    miss_l2 = list(l2_lines)
    lhs0, rhs0 = miss_l2[0].split(":", 1)
    toks0 = rhs0.strip().split()
    miss_l2[0] = f"{lhs0}: {' '.join(toks0[:-1])}"
    t8 = verify_2evrp.verify_solution_text(inst, make_sol(l1_lines, miss_l2, good.recomputed_cost))
    assert not t8.ok and "missing" in t8.reason.lower()

    # 9. Out-of-range satellite id in L2Route
    oob_s = list(l2_lines)
    oob_s[0] = re.sub(r"\[Sat \d+\]", f"[Sat {inst.n_sat + 1}]", oob_s[0])
    t9 = verify_2evrp.verify_solution_text(inst, make_sol(l1_lines, oob_s, good.recomputed_cost))
    assert not t9.ok and "out-of-range satellite" in t9.reason.lower()

    # 10. Out-of-range customer id (0)
    oob_c = list(l2_lines)
    oob_c[0] = oob_c[0] + " 0"
    t10 = verify_2evrp.verify_solution_text(inst, make_sol(l1_lines, oob_c, good.recomputed_cost))
    assert not t10.ok and "out-of-range customer" in t10.reason.lower()

    # 11. Downward cost tamper (omitting L1 cost from total Cost)
    t11 = verify_2evrp.verify_solution_text(inst, make_sol(l1_lines, l2_lines, good.l2_cost))
    assert not t11.ok and "cost mismatch" in t11.reason.lower()

    # 12. Empty L1Route
    t12 = verify_2evrp.verify_solution_text(inst, make_sol(["L1Route #1: "], l2_lines, good.recomputed_cost))
    assert not t12.ok and "empty l1route" in t12.reason.lower()


def test_live_compile_selftest_and_four_modes() -> None:
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "bw_2evrp_prism_test.exe"
        comp = subprocess.run(
            [
                "g++", "-O3", "-march=native", "-fopenmp", "-std=c++20",
                "-Wall", "-Wextra", "-Werror",
                str(SOLVER_SRC), "-o", str(exe),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert comp.returncode == 0, f"Compile failed:\n{comp.stderr}"

        st = subprocess.run([str(exe), "--self-test"], capture_output=True, text=True, check=False)
        assert st.returncode == 0, f"Self-test failed:\n{st.stdout}\n{st.stderr}"
        assert "500-trial Exact Hall/MaxFlow L1 Split-Delivery PASS" in st.stdout
        assert "5000-trial coupled LS delta verification PASS" in st.stdout

        inst_p = DATA_DIR / "blind" / "Set2_E-n22-k4-s6-17.2evrp"
        for mode in ("greedy_nearest_sat_cw", "decoupled_l2_only", "hgs_2evrp_nol1exact_nosisrs", "prism"):
            sol_out = Path(td) / f"smoke_{mode}.2evrp.sol"
            run = subprocess.run(
                [
                    str(exe), "--instance", str(inst_p), "--mode", mode,
                    "--time", "0.20", "--seed", "42", "--threads", "1",
                    "--sol", str(sol_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert run.returncode == 0, f"Mode {mode} failed:\n{run.stderr}"
            vr = verify_2evrp.verify_solution_file(inst_p, sol_out)
            assert vr.ok, f"Smoke cert failed for {mode}: {vr.reason}"


def test_all_465_persisted_certificates_zero_trust_replay() -> None:
    res = json.loads((RESULTS_DIR / "two_echelon_93_results.json").read_text(encoding="utf-8"))
    registry = {r["id"]: r for r in json.loads((DATA_DIR / "two_echelon_registry.json").read_text(encoding="utf-8"))}

    checked = 0
    for mode, rows in res["part_a_ablation_per_instance"].items():
        assert len(rows) == 93
        for row in rows:
            inst_p = BASE_DIR / registry[row["id"]]["blind_path"]
            sol_p = BASE_DIR / row["cert_relpath"]
            assert sol_p.exists(), f"Missing cert {sol_p}"
            vr = verify_2evrp.verify_solution_file(inst_p, sol_p)
            assert vr.ok, f"Cert failed zero-trust replay: {row['id']} ({mode}): {vr.reason}"
            assert abs(vr.recomputed_cost - row["cost"]) < 1e-4
            checked += 1

    rows_24 = res["part_b_24t_per_instance"]
    assert len(rows_24) == 93
    for row in rows_24:
        inst_p = BASE_DIR / registry[row["id"]]["blind_path"]
        sol_p = BASE_DIR / row["cert_relpath"]
        assert sol_p.exists(), f"Missing 24T cert {sol_p}"
        vr = verify_2evrp.verify_solution_file(inst_p, sol_p)
        assert vr.ok, f"24T cert failed zero-trust replay: {row['id']}: {vr.reason}"
        assert abs(vr.recomputed_cost - row["cost"]) < 1e-4
        # Ensure zero impossible beats on 2012 proven OPT Set2/Set3 instances
        if row["opt_flag_2012"]:
            assert vr.recomputed_cost >= row["bks_2012"] - 0.015, (
                f"Impossible beat on proven OPT {row['id']}: {vr.recomputed_cost} < {row['bks_2012']}"
            )
        checked += 1

    assert checked == 465, f"Expected 465 verified certificates, got {checked}"


def test_ablation_monotonicity_and_wilcoxon_replay() -> None:
    res = json.loads((RESULTS_DIR / "two_echelon_93_results.json").read_text(encoding="utf-8"))
    ab = res["part_a_ablation_per_instance"]
    modes = ["greedy_nearest_sat_cw", "decoupled_l2_only", "hgs_2evrp_nol1exact_nosisrs", "prism"]
    means = [sum(r["gap_pct"] for r in ab[m]) / len(ab[m]) for m in modes]
    assert means[0] > means[1] > means[2] > means[3], f"Non-monotonic ablation means: {means}"

    prism_costs = [r["cost"] for r in ab["prism"]]
    for base in modes[:-1]:
        base_costs = [r["cost"] for r in ab[base]]
        diffs = [b - p for b, p in zip(base_costs, prism_costs)]
        nz = [d for d in diffs if abs(d) > 1e-9]
        _, pval = stats.wilcoxon(nz, alternative="two-sided")
        assert pval < 0.01, f"Wilcoxon not significant vs {base}: p={pval}"
        stored_p = res["part_a_wilcoxon_tests"][f"prism_vs_{base}"]["p_value"]
        assert abs(pval - stored_p) <= max(1e-12, stored_p * 1e-6)


def test_generic_hygiene_and_zero_leakage() -> None:
    pat_win_user = re.compile(r"[A-Za-z]:\\Users\\")
    pat_unix_home = re.compile(r"/home/[a-zA-Z0-9_-]+/")
    pat_handle = re.compile(r"@[a-zA-Z0-9_-]+")

    scan_files = [
        p for p in BASE_DIR.rglob("*")
        if p.is_file()
        and p.suffix in {".cpp", ".py", ".md", ".json"}
        and "raw" not in p.parts
        and "__pycache__" not in p.parts
    ]
    assert len(scan_files) >= 7
    for p in scan_files:
        text = p.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Em dash found in {p.name}"
        assert "\u2013" not in text, f"En dash found in {p.name}"
        assert not pat_win_user.search(text), f"Local Windows path leak in {p.name}"
        assert not pat_unix_home.search(text), f"Local Unix path leak in {p.name}"
        assert not pat_handle.search(text), f"Unexpected handle token in {p.name}"
