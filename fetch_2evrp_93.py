"""Download and canonicalize all 93 official 2E-CVRP benchmark instances
(Perboli Set 2 [21] + Perboli Set 3 [18] + Crainic Set 4 [54]) from
`yazhuo/2E-VRP` with verbatim reference BKS/OPT parsed directly from
Hemmelmayr, Cordeau & Crainic (2012, Computers & Operations Research 39:3215-3228)
Tables 6, 7, and 8 (taking min(prior_BKS, ALNS_min) so reference BKS is always the
tightest published value in the table).

All canonical `.2evrp` files emitted for solver consumption are strictly blind
(ZERO BKS or reference cost fields). All raw and blind files are SHA-256 pinned
in `data/manifest_sha256.json`.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
BLIND_DIR = DATA_DIR / "blind"

YAZHUO_TREE_URL = "https://api.github.com/repos/yazhuo/2E-VRP/git/trees/HEAD?recursive=1"
YAZHUO_RAW_BASE = "https://raw.githubusercontent.com/yazhuo/2E-VRP/master/"
HEMMELMAYR_TXT_URL = (
    "https://raw.githubusercontent.com/18035961401/xiaolunwen/main/"
    "literature_corpus_200plus_20260614/texts/"
    "supp012_2012_Hemmelmayr_qvns_vns_qlearning_An_adaptive_large_neighborhood_search_heuristic_for_Two.txt"
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def normalize_inst_key(name: str) -> str:
    """Normalize zero-padded satellite numbers (e.g. s06-17 -> s6-17, s02-04 -> s2-4)."""
    stem = name.replace(".dat", "").strip()
    if stem.startswith("E-"):
        parts = stem.split("-s", 1)
        if len(parts) == 2:
            sats = "-".join(str(int(x)) for x in parts[1].split("-"))
            return f"{parts[0]}-s{sats}"
    return stem


def parse_hemmelmayr_tables(txt: str) -> dict[str, tuple[float, bool]]:
    """Parse Tables 6 (Set 2), 7 (Set 3), and 8 (Set 4) verbatim from Hemmelmayr 2012."""
    bks_map: dict[str, tuple[float, bool]] = {}

    # Normalize line breaks where superscript 'n' (proven OPT star in PDF extraction) wraps onto next line
    cleaned = re.sub(r"\r\n?", "\n", txt)
    cleaned = re.sub(r"\n(n\s+\d)", r" \1", cleaned)
    cleaned = re.sub(r"/C0\s+", "-", cleaned)

    # Table 6 (Set 2) & Table 7 (Set 3): lines starting with E-n...
    t6_start = cleaned.index("Table 6")
    t8_start = cleaned.index("Table 8")
    t9_start = cleaned.index("Table 9")

    t67 = cleaned[t6_start:t8_start]
    pat_e = re.compile(
        r"^(E-n\d+-k\d+-s[\d-]+)\s+(\d+\.\d+|\d+)\s+(n\s+)?(\d+\.\d+|\d+)\s+",
        re.MULTILINE,
    )
    for m in pat_e.finditer(t67):
        key = normalize_inst_key(m.group(1))
        prior_bks = float(m.group(2))
        is_opt = bool(m.group(3))
        alns_avg = float(m.group(4))
        # Take tightest of prior_bks and alns_avg
        val = min(prior_bks, alns_avg)
        bks_map[key] = (round(val, 2), is_opt)

    # Table 8 (Set 4): lines starting with Instance50-s...
    t8 = cleaned[t8_start:t9_start]
    # Join wrapped lines inside Table 8
    t8 = re.sub(r"\n(?!(?:Instance50-|Table |Avg\.|V\.C\.))", " ", t8)
    pat_s4 = re.compile(
        r"^(Instance50-s\d+-\d+)\.dat\s+(\d+(?:\.\d+)?)\s+.+?\s+(\d+(?:\.\d+)?)\s+-?\d+(?:\.\d+)?\s+(\d+(?:\.\d+)?)\s+",
        re.MULTILINE,
    )
    for m in pat_s4.finditer(t8):
        key = normalize_inst_key(m.group(1))
        prior_bks = float(m.group(2))
        alns_avg = float(m.group(3))
        alns_min = float(m.group(4))
        val = min(prior_bks, alns_avg, alns_min)
        bks_map[key] = (round(val, 2), False)

    return bks_map


def parse_yazhuo_dat(text: str) -> dict:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    hdr: dict[str, str] = {}
    sec = "HDR"
    depot_xy: tuple[float, float] | None = None
    cust_xy: dict[int, tuple[float, float]] = {}
    sat_xy: list[tuple[float, float]] = []
    cust_dem: dict[int, int] = {}

    for ln in lines:
        if ln.startswith("FLEET_SECTION"):
            sec = "FLEET"
            continue
        if ln.startswith("NODE_COORD_SECTION"):
            sec = "NODE_COORD"
            continue
        if ln.startswith("SATELLITE_SECTION"):
            sec = "SAT"
            continue
        if ln.startswith("DEMAND_SECTION"):
            sec = "DEMAND"
            continue
        if ln.startswith("DEPOT_SECTION"):
            sec = "DEPOT"
            continue
        if ln == "EOF":
            break

        if sec in ("HDR", "FLEET"):
            if ":" in ln:
                k, v = ln.split(":", 1)
                hdr[k.strip()] = v.strip()
        elif sec == "NODE_COORD":
            parts = ln.split()
            nid = int(parts[0])
            x, y = float(parts[1]), float(parts[2])
            if nid == 0:
                depot_xy = (x, y)
            else:
                cust_xy[nid] = (x, y)
        elif sec == "SAT":
            parts = ln.split()
            sat_xy.append((float(parts[1]), float(parts[2])))
        elif sec == "DEMAND":
            parts = ln.split()
            nid = int(parts[0])
            dem = int(round(float(parts[1])))
            if nid > 0:
                cust_dem[nid] = dem

    n_sat = int(hdr["SATELLITES"])
    n_cust = int(hdr["CUSTOMERS"])
    l1_cap = int(round(float(hdr["L1CAPACITY"])))
    l2_cap = int(round(float(hdr["L2CAPACITY"])))
    l1_fleet = int(hdr["L1FLEET"])
    l2_fleet = int(hdr["L2FLEET"])

    assert depot_xy is not None, "Missing depot coord (node 0)"
    assert len(sat_xy) == n_sat, f"Expected {n_sat} satellites, got {len(sat_xy)}"
    assert len(cust_xy) == n_cust, f"Expected {n_cust} customers, got {len(cust_xy)}"
    assert len(cust_dem) == n_cust, f"Expected {n_cust} demands, got {len(cust_dem)}"

    custs = [(cust_xy[i][0], cust_xy[i][1], cust_dem[i]) for i in range(1, n_cust + 1)]
    tot_dem = sum(c[2] for c in custs)
    assert tot_dem <= l1_fleet * l1_cap, f"Infeasible L1 fleet capacity: {tot_dem} > {l1_fleet}*{l1_cap}"
    assert tot_dem <= l2_fleet * l2_cap, f"Infeasible L2 fleet capacity: {tot_dem} > {l2_fleet}*{l2_cap}"
    assert max(c[2] for c in custs) <= l2_cap, "Customer demand exceeds L2 capacity"

    return {
        "raw_header_name": hdr["NAME"],
        "n_sat": n_sat,
        "n_cust": n_cust,
        "l1_cap": l1_cap,
        "l2_cap": l2_cap,
        "l1_fleet": l1_fleet,
        "l2_fleet": l2_fleet,
        "depot_xy": depot_xy,
        "sat_xy": sat_xy,
        "custs": custs,
        "total_demand": tot_dem,
    }


def format_blind_2evrp(inst_id: str, family: str, parsed: dict) -> str:
    dx, dy = parsed["depot_xy"]
    out = [
        f"NAME : {inst_id}",
        f"FAMILY : {family}",
        f"NUM_SATELLITES : {parsed['n_sat']}",
        f"NUM_CUSTOMERS : {parsed['n_cust']}",
        f"L1_CAPACITY : {parsed['l1_cap']}",
        f"L2_CAPACITY : {parsed['l2_cap']}",
        f"L1_FLEET : {parsed['l1_fleet']}",
        f"L2_FLEET : {parsed['l2_fleet']}",
        "EDGE_WEIGHT_TYPE : EXACT_EUC",
        "DEPOT_SECTION",
        f"0 {dx:.6f} {dy:.6f}",
        "SATELLITE_SECTION",
    ]
    for s, (sx, sy) in enumerate(parsed["sat_xy"], start=1):
        out.append(f"{s} {sx:.6f} {sy:.6f} 0.000000")
    out.append("CUSTOMER_SECTION")
    for c, (cx, cy, dem) in enumerate(parsed["custs"], start=1):
        out.append(f"{c} {cx:.6f} {cy:.6f} {dem}")
    out.append("EOF")
    return "\n".join(out) + "\n"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    BLIND_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, str] = {}

    # 1. Fetch & pin verbatim Hemmelmayr 2012 BKS tables
    hem_path = RAW_DIR / "hemmelmayr_2012_tables.txt"
    if not hem_path.exists():
        hem_bytes = urllib.request.urlopen(HEMMELMAYR_TXT_URL).read()
        hem_path.write_bytes(hem_bytes)
    else:
        hem_bytes = hem_path.read_bytes()
    manifest["raw/hemmelmayr_2012_tables.txt"] = sha256_bytes(hem_bytes)
    bks_map = parse_hemmelmayr_tables(hem_bytes.decode("utf-8", errors="replace"))
    print(f"Parsed {len(bks_map)} reference BKS entries from Hemmelmayr (2012) Tables 6, 7, 8.")

    # 2. Fetch yazhuo/2E-VRP dataset tree
    req = urllib.request.Request(YAZHUO_TREE_URL, headers={"User-Agent": "Mozilla/5.0"})
    tree = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))["tree"]
    dat_paths = sorted(
        x["path"] for x in tree
        if x["path"].startswith("src/dataset/Set") and x["path"].endswith(".dat")
    )
    assert len(dat_paths) == 93, f"Expected 93 official 2E-CVRP files, got {len(dat_paths)}"

    registry: list[dict] = []
    for rel_gh in dat_paths:
        parts = rel_gh.split("/")
        fam = parts[2]  # Set2, Set3, Set4
        fname = parts[3]
        raw_fam_dir = RAW_DIR / fam
        raw_fam_dir.mkdir(parents=True, exist_ok=True)
        raw_file = raw_fam_dir / fname
        if not raw_file.exists():
            raw_bytes = urllib.request.urlopen(YAZHUO_RAW_BASE + rel_gh).read()
            raw_file.write_bytes(raw_bytes)
        else:
            raw_bytes = raw_file.read_bytes()
        manifest[f"raw/{fam}/{fname}"] = sha256_bytes(raw_bytes)

        parsed = parse_yazhuo_dat(raw_bytes.decode("utf-8", errors="replace"))
        norm_key = normalize_inst_key(fname)
        assert norm_key in bks_map, f"Missing BKS for {norm_key} ({fname})"
        bks_val, is_opt = bks_map[norm_key]

        inst_id = f"{fam}_{norm_key}"
        blind_text = format_blind_2evrp(inst_id, fam, parsed)
        blind_path = BLIND_DIR / f"{inst_id}.2evrp"
        blind_path.write_text(blind_text, encoding="utf-8", newline="\n")
        manifest[f"blind/{inst_id}.2evrp"] = sha256_file(blind_path)

        registry.append({
            "id": inst_id,
            "family": fam,
            "raw_name": fname,
            "n_sat": parsed["n_sat"],
            "n_cust": parsed["n_cust"],
            "l1_cap": parsed["l1_cap"],
            "l2_cap": parsed["l2_cap"],
            "l1_fleet": parsed["l1_fleet"],
            "l2_fleet": parsed["l2_fleet"],
            "total_demand": parsed["total_demand"],
            "min_l1_lb": math.ceil(parsed["total_demand"] / parsed["l1_cap"]),
            "min_l2_lb": math.ceil(parsed["total_demand"] / parsed["l2_cap"]),
            "bks": bks_val,
            "opt_flag_2012": is_opt,
            "bks_source": "Hemmelmayr, Cordeau & Crainic (2012) Computers & OR 39:3215-3228 Tables 6-8",
            "blind_path": f"data/blind/{inst_id}.2evrp",
        })

    (DATA_DIR / "two_echelon_registry.json").write_text(
        json.dumps(registry, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (DATA_DIR / "manifest_sha256.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    print(f"Fetched & canonicalized {len(registry)} official 2E-CVRP instances:")
    for fam in ("Set2", "Set3", "Set4"):
        sub = [r for r in registry if r["family"] == fam]
        ns = [r["n_cust"] for r in sub]
        ss = sorted(set(r["n_sat"] for r in sub))
        k1s = sorted(set(r["l1_fleet"] for r in sub))
        k2s = sorted(set(r["l2_fleet"] for r in sub))
        print(
            f"  {fam:5s}: {len(sub):2d} inst | n in [{min(ns)}..{max(ns)}] | S={ss} "
            f"| K1={k1s} | K2={k2s} | mean_BKS={sum(r['bks'] for r in sub)/len(sub):.2f}"
        )


if __name__ == "__main__":
    main()
