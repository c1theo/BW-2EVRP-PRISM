"""Independent zero-trust verifier for Two-Echelon Capacitated Vehicle Routing Problem
(`2E-CVRP`) certificates (`.2evrp.sol`) against strictly blind `.2evrp` instances.

Enforces ALL exact 2E-CVRP feasibility invariants:
  1. Every customer 1..n visited once and only once across 2nd-echelon routes (bijection).
  2. Zero empty 1st-echelon or 2nd-echelon routes.
  3. 2nd-echelon vehicle capacity load(r2) <= Q2 and total 2nd-echelon routes <= K2.
  4. 1st-echelon split-delivery load(r1) = sum_{s in r1} q_{r1,s} <= Q1, q_{r1,s} > 0,
     each satellite appears at most once per 1st-echelon route, total 1st-echelon routes <= K1.
  5. Exact echelon flow conservation at EVERY satellite s = 1..S:
     sum_{r1} q_{r1,s} == sum_{r2 at s} load(r2).
  6. Exact double-precision Euclidean objective recomputation:
     Cost == L1_travel + L2_travel + sum_s handling_cost[s] * D_s within <= 1e-3.

Zero shared code with `bw_2evrp_prism.cpp`. Standard library only.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path


class TwoEchelonInstance:
    def __init__(
        self,
        name: str,
        family: str,
        n_sat: int,
        n_cust: int,
        l1_cap: int,
        l2_cap: int,
        l1_fleet: int,
        l2_fleet: int,
        depot_xy: tuple[float, float],
        sat_xy: list[tuple[float, float]],
        sat_handling: list[float],
        cust_xy: list[tuple[float, float]],
        cust_dem: list[int],
    ) -> None:
        self.name = name
        self.family = family
        self.n_sat = n_sat
        self.n_cust = n_cust
        self.l1_cap = l1_cap
        self.l2_cap = l2_cap
        self.l1_fleet = l1_fleet
        self.l2_fleet = l2_fleet
        self.depot_xy = depot_xy
        self.sat_xy = sat_xy
        self.sat_handling = sat_handling
        self.cust_xy = cust_xy
        self.cust_dem = cust_dem

    def dist(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])


class VerifyResult:
    def __init__(
        self,
        ok: bool,
        reason: str = "OK",
        recomputed_cost: float = 0.0,
        claimed_cost: float = 0.0,
        l1_cost: float = 0.0,
        l2_cost: float = 0.0,
        handling_cost: float = 0.0,
        n_l1_routes: int = 0,
        n_l2_routes: int = 0,
        sat_demands: list[int] | None = None,
    ) -> None:
        self.ok = ok
        self.reason = reason
        self.recomputed_cost = recomputed_cost
        self.claimed_cost = claimed_cost
        self.l1_cost = l1_cost
        self.l2_cost = l2_cost
        self.handling_cost = handling_cost
        self.n_l1_routes = n_l1_routes
        self.n_l2_routes = n_l2_routes
        self.sat_demands = sat_demands if sat_demands is not None else []


def parse_2evrp_instance(path: Path) -> TwoEchelonInstance:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hdr: dict[str, str] = {}
    i = 0
    while i < len(lines) and lines[i] != "DEPOT_SECTION":
        if ":" in lines[i]:
            k, v = lines[i].split(":", 1)
            hdr[k.strip()] = v.strip()
        i += 1
    if i >= len(lines) or lines[i] != "DEPOT_SECTION":
        raise ValueError(f"Missing DEPOT_SECTION in {path}")
    i += 1
    dp = lines[i].split()
    if int(dp[0]) != 0:
        raise ValueError("Depot id must be 0")
    depot_xy = (float(dp[1]), float(dp[2]))
    i += 1
    if i >= len(lines) or lines[i] != "SATELLITE_SECTION":
        raise ValueError(f"Missing SATELLITE_SECTION in {path}")
    i += 1

    n_sat = int(hdr["NUM_SATELLITES"])
    n_cust = int(hdr["NUM_CUSTOMERS"])
    sat_xy: list[tuple[float, float]] = []
    sat_handling: list[float] = []
    while i < len(lines) and lines[i] != "CUSTOMER_SECTION":
        parts = lines[i].split()
        sid = int(parts[0])
        if sid != len(sat_xy) + 1:
            raise ValueError(f"Satellite id mismatch: expected {len(sat_xy) + 1}, got {sid}")
        sat_xy.append((float(parts[1]), float(parts[2])))
        sat_handling.append(float(parts[3]) if len(parts) > 3 else 0.0)
        i += 1
    if len(sat_xy) != n_sat:
        raise ValueError(f"Expected {n_sat} satellites, got {len(sat_xy)}")
    if i >= len(lines) or lines[i] != "CUSTOMER_SECTION":
        raise ValueError(f"Missing CUSTOMER_SECTION in {path}")
    i += 1

    cust_xy: list[tuple[float, float]] = []
    cust_dem: list[int] = []
    while i < len(lines) and lines[i] != "EOF":
        parts = lines[i].split()
        cid = int(parts[0])
        if cid != len(cust_xy) + 1:
            raise ValueError(f"Customer id mismatch: expected {len(cust_xy) + 1}, got {cid}")
        cust_xy.append((float(parts[1]), float(parts[2])))
        cust_dem.append(int(parts[3]))
        i += 1
    if len(cust_xy) != n_cust:
        raise ValueError(f"Expected {n_cust} customers, got {len(cust_xy)}")

    return TwoEchelonInstance(
        name=hdr["NAME"],
        family=hdr["FAMILY"],
        n_sat=n_sat,
        n_cust=n_cust,
        l1_cap=int(hdr["L1_CAPACITY"]),
        l2_cap=int(hdr["L2_CAPACITY"]),
        l1_fleet=int(hdr["L1_FLEET"]),
        l2_fleet=int(hdr["L2_FLEET"]),
        depot_xy=depot_xy,
        sat_xy=sat_xy,
        sat_handling=sat_handling,
        cust_xy=cust_xy,
        cust_dem=cust_dem,
    )


def verify_solution_text(inst: TwoEchelonInstance, sol_text: str, cost_tol: float = 1e-3) -> VerifyResult:
    """Expected certificate format:
      L1Route #1: 1(6000) 2(5000)
      ...
      L2Route #1 [Sat 1]: 3 5 8
      ...
      Cost <total_cost>
    """
    l1_routes: list[list[tuple[int, int]]] = []
    l2_routes: list[tuple[int, list[int]]] = []
    claimed_cost: float | None = None

    pat_stop = re.compile(r"^(\d+)\((-?\d+)\)$")

    for raw_ln in sol_text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("L1Route #"):
            if ":" not in ln:
                return VerifyResult(False, f"Malformed L1Route line: {ln}")
            rhs = ln.split(":", 1)[1].strip()
            if not rhs:
                return VerifyResult(False, f"Empty L1Route not permitted: {ln}")
            stops: list[tuple[int, int]] = []
            for tok in rhs.split():
                m = pat_stop.match(tok)
                if not m:
                    return VerifyResult(False, f"Malformed L1Route stop token '{tok}' in {ln}")
                stops.append((int(m.group(1)), int(m.group(2))))
            l1_routes.append(stops)
        elif ln.startswith("L2Route #"):
            if ":" not in ln or "[Sat " not in ln or "]" not in ln:
                return VerifyResult(False, f"Malformed L2Route line: {ln}")
            lhs, rhs = ln.split(":", 1)
            lb = lhs.find("[Sat ")
            rb = lhs.find("]", lb)
            if lb < 0 or rb < 0:
                return VerifyResult(False, f"Malformed Sat bracket: {ln}")
            try:
                sid = int(lhs[lb + 5 : rb].strip())
            except ValueError:
                return VerifyResult(False, f"Non-integer satellite id in {ln}")
            toks = rhs.strip().split()
            if not toks:
                return VerifyResult(False, f"Empty L2Route not permitted: {ln}")
            try:
                seq = [int(t) for t in toks]
            except ValueError:
                return VerifyResult(False, f"Non-integer customer id in {ln}")
            l2_routes.append((sid, seq))
        elif ln.startswith("Cost "):
            parts = ln.split()
            if len(parts) < 2:
                return VerifyResult(False, "Malformed Cost line")
            try:
                claimed_cost = float(parts[1])
            except ValueError:
                return VerifyResult(False, f"Non-numeric Cost value: {parts[1]}")
        elif ln.startswith(("L1Cost", "L2Cost", "HandlingCost", "L1Routes", "L2Routes", "Mode", "Seed")):
            continue
        else:
            return VerifyResult(False, f"Unexpected line in certificate: {ln}")

    if claimed_cost is None or not math.isfinite(claimed_cost):
        return VerifyResult(False, "Missing or non-finite Cost line")
    if not l1_routes:
        return VerifyResult(False, "No L1Route found in certificate")
    if not l2_routes:
        return VerifyResult(False, "No L2Route found in certificate")
    if len(l1_routes) > inst.l1_fleet:
        return VerifyResult(False, f"L1 fleet limit violated: {len(l1_routes)} > K1={inst.l1_fleet}")
    if len(l2_routes) > inst.l2_fleet:
        return VerifyResult(False, f"L2 fleet limit violated: {len(l2_routes)} > K2={inst.l2_fleet}")

    # Verify L2 routes: bijection, L2 capacity, accumulate per-satellite demand
    seen_cust: set[int] = set()
    sat_dem_l2 = [0] * inst.n_sat
    l2_terms: list[float] = []

    for r_idx, (sid, seq) in enumerate(l2_routes, start=1):
        if sid < 1 or sid > inst.n_sat:
            return VerifyResult(False, f"L2Route #{r_idx} references out-of-range satellite {sid}")
        s_xy = inst.sat_xy[sid - 1]
        prev_xy = s_xy
        r_load = 0
        for cid in seq:
            if cid < 1 or cid > inst.n_cust:
                return VerifyResult(False, f"L2Route #{r_idx} references out-of-range customer {cid}")
            if cid in seen_cust:
                return VerifyResult(False, f"Duplicate customer visit: customer {cid}")
            seen_cust.add(cid)
            r_load += inst.cust_dem[cid - 1]
            c_xy = inst.cust_xy[cid - 1]
            l2_terms.append(inst.dist(prev_xy, c_xy))
            prev_xy = c_xy
        l2_terms.append(inst.dist(prev_xy, s_xy))
        if r_load > inst.l2_cap:
            return VerifyResult(False, f"L2Route #{r_idx} capacity violated: load {r_load} > Q2={inst.l2_cap}")
        sat_dem_l2[sid - 1] += r_load

    if len(seen_cust) != inst.n_cust:
        missing = sorted(set(range(1, inst.n_cust + 1)) - seen_cust)
        return VerifyResult(False, f"Missing {len(missing)} customer(s), e.g. {missing[:5]}")

    # Verify L1 routes: positive delivery quantities, unique satellite per L1 route, L1 capacity
    sat_deliv_l1 = [0] * inst.n_sat
    l1_terms: list[float] = []

    for r_idx, stops in enumerate(l1_routes, start=1):
        prev_xy = inst.depot_xy
        r_load = 0
        seen_sats_in_route: set[int] = set()
        for sid, qty in stops:
            if sid < 1 or sid > inst.n_sat:
                return VerifyResult(False, f"L1Route #{r_idx} references out-of-range satellite {sid}")
            if sid in seen_sats_in_route:
                return VerifyResult(False, f"L1Route #{r_idx} revisits satellite {sid}")
            seen_sats_in_route.add(sid)
            if qty <= 0:
                return VerifyResult(False, f"L1Route #{r_idx} has non-positive delivery qty {qty} at satellite {sid}")
            r_load += qty
            sat_deliv_l1[sid - 1] += qty
            s_xy = inst.sat_xy[sid - 1]
            l1_terms.append(inst.dist(prev_xy, s_xy))
            prev_xy = s_xy
        l1_terms.append(inst.dist(prev_xy, inst.depot_xy))
        if r_load > inst.l1_cap:
            return VerifyResult(False, f"L1Route #{r_idx} capacity violated: load {r_load} > Q1={inst.l1_cap}")

    # Exact echelon flow conservation at every satellite
    for s in range(inst.n_sat):
        if sat_deliv_l1[s] != sat_dem_l2[s]:
            return VerifyResult(
                False,
                f"Echelon flow conservation violated at satellite {s + 1}: "
                f"L1 delivered {sat_deliv_l1[s]} != L2 demand {sat_dem_l2[s]}",
            )

    l1_cost = math.fsum(l1_terms)
    l2_cost = math.fsum(l2_terms)
    handling_cost = math.fsum(inst.sat_handling[s] * sat_dem_l2[s] for s in range(inst.n_sat))
    recomputed = l1_cost + l2_cost + handling_cost

    if abs(recomputed - claimed_cost) > cost_tol:
        return VerifyResult(
            False,
            f"Cost mismatch: claimed={claimed_cost:.6f} vs recomputed={recomputed:.6f} "
            f"(diff={abs(recomputed - claimed_cost):.6f})",
            recomputed_cost=recomputed,
            claimed_cost=claimed_cost,
        )

    return VerifyResult(
        ok=True,
        reason="OK",
        recomputed_cost=recomputed,
        claimed_cost=claimed_cost,
        l1_cost=l1_cost,
        l2_cost=l2_cost,
        handling_cost=handling_cost,
        n_l1_routes=len(l1_routes),
        n_l2_routes=len(l2_routes),
        sat_demands=sat_dem_l2,
    )


def verify_solution_file(inst_path: Path, sol_path: Path, cost_tol: float = 1e-3) -> VerifyResult:
    inst = parse_2evrp_instance(inst_path)
    return verify_solution_text(inst, sol_path.read_text(encoding="utf-8"), cost_tol=cost_tol)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python verify_2evrp.py <instance.2evrp> <solution.2evrp.sol>")
        sys.exit(2)
    res = verify_solution_file(Path(sys.argv[1]), Path(sys.argv[2]))
    if res.ok:
        print(
            f"PASS cost={res.recomputed_cost:.6f} L1={res.l1_cost:.4f} ({res.n_l1_routes} rts) "
            f"L2={res.l2_cost:.4f} ({res.n_l2_routes} rts) sat_dems={res.sat_demands}"
        )
        sys.exit(0)
    else:
        print(f"FAIL {res.reason}")
        sys.exit(1)
