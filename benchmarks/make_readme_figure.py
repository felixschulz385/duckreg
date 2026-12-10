#!/usr/bin/env python3
"""Generate docs/img/benchmark-speed.svg directly from saved sciCORE benchmark CSVs.

Produces a self-contained, GitHub light/dark-safe 3-panel SVG figure:
  Panel A: 100M-row out-of-core survival matrix & wall time across 2-192 GB RAM caps (ooc-20261209)
  Panel B: Hard 10M-row fixed-effect graphs, log-scale wall time (demean-night)
  Panel C: Parquet peak RAM & wall time at 1M-10M rows (std-parquet-v06)
"""

from __future__ import annotations

import argparse
import html
import math
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = REPO_ROOT / "benchmarks/runs"
DEFAULT_OUT = REPO_ROOT / "docs/img/benchmark-speed.svg"


def _fmt_sec(val: float) -> str:
    if val >= 3600:
        return f"{val / 3600:.1f}h"
    if val >= 100:
        return f"{val:.0f}s"
    if val >= 10:
        return f"{val:.1f}s"
    return f"{val:.2f}s"


def _fmt_gb(mb: float) -> str:
    gb = mb / 1024.0
    return f"{gb:.1f} GB" if gb >= 1.0 else f"{mb:.0f} MB"


def build_svg(runs_dir: Path) -> str:
    std = pd.read_csv(runs_dir / "std_parquet_v06_results.csv")
    ooc = pd.read_csv(runs_dir / "ooc_results.csv")
    dem = pd.read_csv(runs_dir / "demean_results.csv")

    # --- Panel A data: 100M OOC survival & runtime ---
    caps = [192, 32, 16, 8, 4, 2]
    ooc_specs = [
        ("ooc_low_fe", "pooled", "Pooled HC1 (100M)"),
        ("ooc_low_fe", "fe", "2-FE Low CRV1 (100M)"),
        ("ooc_low_fe", "iv", "2SLS Low CRV1 (100M)"),
        ("ooc_high_fe", "fe", "2-FE High 1M×200k"),
        ("ooc_high_fe", "iv", "2SLS High 1M×200k"),
    ]
    ooc_lookup: dict[tuple[str, str, int, str], tuple[str, float, float]] = {}
    for (tr, mod, cap, pkg), grp in ooc.groupby(["track", "model", "memory_gb", "package"]):
        ooc_lookup[(str(tr), str(mod), int(cap), str(pkg))] = (
            str(grp["status"].iloc[0]),
            float(grp["wall_seconds"].median()) if grp["wall_seconds"].notna().any() else math.nan,
            float(grp["peak_rss_mb"].median()) if grp["peak_rss_mb"].notna().any() else math.nan,
        )

    # --- Panel B data: 10M hard FE shapes (validated duckdb backend; 10M uses single cold run) ---
    shapes_df = dem[
        (dem["track"] == "shapes")
        & (dem["N"] >= 9_000_000)
        & (dem["demean_backend"] == "duckdb")
    ]

    def _shape_row(fe_struct: str, col: str | None, val: float | None) -> dict[str, tuple[str, float]]:
        sub = shapes_df[shapes_df["fe_structure"] == fe_struct]
        if col is not None and val is not None:
            sub = sub[sub[col] == val]
        if "steady" in sub["phase"].values:
            sub = sub[sub["phase"] == "steady"]
        out: dict[str, tuple[str, float]] = {}
        for pkg in ("duckreg", "fixest", "pyfixest", "duckreg-map"):
            p = sub[sub["package"] == pkg]
            if p.empty:
                continue
            st = str(p["status"].iloc[0])
            ws = float(p["wall_seconds"].median()) if p["wall_seconds"].notna().any() else math.nan
            out[pkg] = (st, ws)
        return out

    panel_b_rows = [
        ("Staggered (W=5, 10M)", _shape_row("staggered", "window", 5.0)),
        ("Worker–Firm (m=30)", _shape_row("workfirm", "movers", 30.0)),
        ("3-Way Staggered", _shape_row("staggered_3fe", "window", 8.0)),
        ("Random Missing 15%", _shape_row("random_missing", "missing", 0.15)),
    ]
    for label, row_data in panel_b_rows:
        st, ws = row_data.get("duckreg", ("missing", math.nan))
        if st != "success" or math.isnan(ws):
            raise ValueError(f"Panel B missing valid duckreg result for {label}: {row_data}")

    # --- Panel C data: std-parquet-v06 peak RSS (GB) + wall time ---
    std_m = std[std["phase"] == "steady"]

    def _std_slice(track: str, model: str, n: int, k: int, vcov: str, threads: int) -> dict[str, tuple[float, float]]:
        sub = std_m[
            (std_m["track"] == track)
            & (std_m["model"] == model)
            & (std_m["N"] == n)
            & (std_m["K"] == k)
            & (std_m["vcov"] == vcov)
            & (std_m["threads"] == threads)
        ]
        out: dict[str, tuple[float, float]] = {}
        for pkg in ("duckreg", "fixest", "pyfixest"):
            p = sub[sub["package"] == pkg]
            if not p.empty:
                out[pkg] = (
                    float(p["peak_rss_mb"].median()) / 1024.0,
                    float(p["wall_seconds"].median()),
                )
        return out

    panel_c_rows = [
        ("10M Pooled (HC1)", _std_slice("scaling", "pooled", 10_000_000, 5, "HC1", 1)),
        ("10M 2-FE (CRV1, 4T)", _std_slice("threading", "fe", 10_000_000, 5, "CRV1", 4)),
        ("10M 2SLS (CRV1, 4T)", _std_slice("threading", "iv", 10_000_000, 5, "CRV1", 4)),
        ("1M Wide K=20 FE", _std_slice("width", "fe", 1_000_000, 20, "HC1", 1)),
    ]

    # Canvas geometry
    W, H = 980, 690
    parts: list[str] = []
    parts.append(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="title desc">
  <title id="title">duckreg v0.6.0 Benchmark Overview (sciCORE HPC)</title>
  <desc id="desc">Three-panel comparison of duckreg v0.6.0 against R fixest and pyfixest across 100M-row out-of-core memory caps, 10M-row hard fixed-effect graphs, and parquet peak memory usage.</desc>
  <style>
    :root {{
      --bg: #ffffff;
      --panel-bg: #f6f8fa;
      --border: #d0d7de;
      --ink: #1f2328;
      --muted: #57606a;
      --grid: #e1e4e8;
      --dr: #2563eb;
      --fx: #059669;
      --pf: #d97706;
      --map: #8b949e;
      --fail-bg: #ffebe9;
      --fail-fg: #cf222e;
      --ok-dr-bg: #dbeafe;
      --ok-dr-fg: #1d4ed8;
      --ok-fx-bg: #d1fae5;
      --ok-fx-fg: #047857;
      --ok-pf-bg: #fef3c7;
      --ok-pf-fg: #b45309;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0d1117;
        --panel-bg: #161b22;
        --border: #30363d;
        --ink: #e6edf3;
        --muted: #8b949e;
        --grid: #21262d;
        --dr: #58a6ff;
        --fx: #3fb950;
        --pf: #f0883e;
        --map: #6e7681;
        --fail-bg: #3c1e20;
        --fail-fg: #ff7b72;
        --ok-dr-bg: #162a45;
        --ok-dr-fg: #79c0ff;
        --ok-fx-bg: #122d1e;
        --ok-fx-fg: #56d364;
        --ok-pf-bg: #352310;
        --ok-pf-fg: #ffa657;
      }}
    }}
    text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: var(--ink); }}
    .title {{ font-size: 16px; font-weight: 700; }}
    .subtitle {{ font-size: 11.5px; fill: var(--muted); }}
    .panel-title {{ font-size: 13px; font-weight: 700; }}
    .panel-sub {{ font-size: 10.5px; fill: var(--muted); }}
    .label {{ font-size: 11px; font-weight: 600; }}
    .small {{ font-size: 10px; fill: var(--muted); }}
    .val {{ font-size: 10px; font-weight: 600; }}
    .cell-ok-dr {{ fill: var(--ok-dr-bg); }}
    .cell-ok-dr-t {{ fill: var(--ok-dr-fg); font-size: 9.5px; font-weight: 600; }}
    .cell-ok-fx {{ fill: var(--ok-fx-bg); }}
    .cell-ok-fx-t {{ fill: var(--ok-fx-fg); font-size: 9.5px; font-weight: 600; }}
    .cell-ok-pf {{ fill: var(--ok-pf-bg); }}
    .cell-ok-pf-t {{ fill: var(--ok-pf-fg); font-size: 9.5px; font-weight: 600; }}
    .cell-fail {{ fill: var(--fail-bg); }}
    .cell-fail-t {{ fill: var(--fail-fg); font-size: 9.5px; font-weight: 600; }}
    .footer {{ font-size: 10px; fill: var(--muted); }}
  </style>

  <!-- Outer GitHub-safe card -->
  <rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="10" fill="var(--bg)" stroke="var(--border)" stroke-width="1"/>

  <!-- Header -->
  <text x="24" y="30" class="title">duckreg v0.6.0 — Out-of-Core Survival, Hard Fixed Effects, and Memory Footprint</text>
  <text x="24" y="47" class="subtitle">Reproducible sciCORE HPC benchmarks vs R fixest and pyfixest · all validated fits match reference β (&lt;1.8e-6) and SE (&lt;8.1e-6)</text>

  <!-- Legend -->
  <g transform="translate(650, 20)">
    <rect x="0" y="0" width="10" height="10" rx="2" fill="var(--dr)"/><text x="15" y="9" class="small">duckreg v0.6</text>
    <rect x="92" y="0" width="10" height="10" rx="2" fill="var(--fx)"/><text x="107" y="9" class="small">fixest (R)</text>
    <rect x="168" y="0" width="10" height="10" rx="2" fill="var(--pf)"/><text x="183" y="9" class="small">pyfixest</text>
    <rect x="236" y="0" width="10" height="10" rx="2" fill="var(--map)"/><text x="251" y="9" class="small">old MAP</text>
  </g>
''')

    # =========================================================================
    # PANEL A: 100M Out-of-Core Memory Cap Survival Matrix (top full width)
    # =========================================================================
    ax, ay, aw, ah = 24, 64, 932, 232
    parts.append(f'  <rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="8" fill="var(--panel-bg)" stroke="var(--border)" stroke-width="1"/>')
    parts.append(f'  <text x="{ax + 14}" y="{ay + 22}" class="panel-title">A. 100M-Row Out-of-Core Parquet (ooc-20261209) — Survival &amp; Wall Time by Memory Cap</text>')
    parts.append(f'  <text x="{ax + 14}" y="{ay + 37}" class="panel-sub">duckreg succeeds 30/30 down to 2 GiB cap (peak RSS 1.11–1.46 GiB); fixest OOMs 22/30 (≤16 GiB); pyfixest fails 25/30 (≤32 GiB)</text>')

    # Columns: 6 memory caps; inside each cap show 3 compact stacked pills (dr / fx / pf)
    left_w = 166
    col_x0 = ax + left_w
    col_w = (aw - left_w - 14) / len(caps)
    hdr_y = ay + 58

    parts.append(f'  <text x="{ax + 14}" y="{hdr_y}" class="label">100M Workload</text>')
    for ci, cap in enumerate(caps):
        cx = col_x0 + ci * col_w + col_w / 2
        parts.append(f'  <text x="{cx:.1f}" y="{hdr_y}" text-anchor="middle" class="label">{cap} GB cap</text>')

    row_y0 = ay + 68
    row_h = 31
    pkg_defs = [
        ("duckreg", "DR", "cell-ok-dr", "cell-ok-dr-t"),
        ("fixest", "FX", "cell-ok-fx", "cell-ok-fx-t"),
        ("pyfixest", "PF", "cell-ok-pf", "cell-ok-pf-t"),
    ]
    for ri, (tr, mod, label) in enumerate(ooc_specs):
        ry = row_y0 + ri * row_h
        if ri > 0:
            parts.append(f'  <line x1="{ax + 12}" y1="{ry - 3}" x2="{ax + aw - 12}" y2="{ry - 3}" stroke="var(--grid)" stroke-width="1"/>')
        parts.append(f'  <text x="{ax + 14}" y="{ry + 17}" class="label">{html.escape(label)}</text>')
        for ci, cap in enumerate(caps):
            bx = col_x0 + ci * col_w + 4
            bw = col_w - 8
            sub_w = (bw - 4) / 3.0
            for pi, (pkg, short, ok_cls, ok_t_cls) in enumerate(pkg_defs):
                px = bx + pi * (sub_w + 2)
                st, ws, _rss = ooc_lookup.get((tr, mod, cap, pkg), ("missing", math.nan, math.nan))
                if st == "success" and not math.isnan(ws):
                    txt = _fmt_sec(ws)
                    parts.append(f'  <rect x="{px:.1f}" y="{ry + 2}" width="{sub_w:.1f}" height="22" rx="4" class="{ok_cls}"/>')
                    parts.append(f'  <text x="{px + sub_w / 2:.1f}" y="{ry + 16}" text-anchor="middle" class="{ok_t_cls}">{txt}</text>')
                else:
                    lbl = "OOM" if st == "oom" else "FAIL"
                    parts.append(f'  <rect x="{px:.1f}" y="{ry + 2}" width="{sub_w:.1f}" height="22" rx="4" class="cell-fail"/>')
                    parts.append(f'  <text x="{px + sub_w / 2:.1f}" y="{ry + 16}" text-anchor="middle" class="cell-fail-t">{lbl}</text>')

    parts.append(f'  <text x="{ax + 14}" y="{ay + ah - 8}" class="small">Each cap shows 3 cells left-to-right: duckreg (blue) · fixest (green) · pyfixest (amber). Red = OOM / process failure.</text>')

    # =========================================================================
    # PANEL B: Hard 10M Fixed-Effect Graphs (bottom-left)
    # =========================================================================
    bx, by, bw, bh = 24, 312, 466, 336
    parts.append(f'  <rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="var(--panel-bg)" stroke="var(--border)" stroke-width="1"/>')
    parts.append(f'  <text x="{bx + 14}" y="{by + 22}" class="panel-title">B. Hard 10M-Row Fixed Effects (log₁₀ seconds)</text>')
    parts.append(f'  <text x="{bx + 14}" y="{by + 37}" class="panel-sub">Exact Cholesky / SQL-PCG vs fixest, pyfixest, old MAP (lower = faster)</text>')

    # Log axis: 1s to 2000s -> log10(1)=0 .. log10(2000)=3.301
    b_left = bx + 146
    b_right = bx + bw - 54
    b_span = b_right - b_left
    log_min, log_max = 0.0, math.log10(2500.0)

    def _log_x(sec: float) -> float:
        s = max(sec, 1.0)
        frac = (math.log10(s) - log_min) / (log_max - log_min)
        return b_left + max(0.0, min(1.0, frac)) * b_span

    # Grid lines at 1, 10, 100, 1000s
    grid_top = by + 54
    grid_bot = by + bh - 34
    for tick in (1, 10, 100, 1000):
        tx = _log_x(tick)
        parts.append(f'  <line x1="{tx:.1f}" y1="{grid_top}" x2="{tx:.1f}" y2="{grid_bot}" stroke="var(--grid)" stroke-width="1" stroke-dasharray="2,2"/>')
        parts.append(f'  <text x="{tx:.1f}" y="{grid_bot + 14}" text-anchor="middle" class="small">{tick}s</text>')

    group_h = (grid_bot - grid_top - 8) / len(panel_b_rows)
    bar_h = 11
    b_pkgs = [("duckreg", "var(--dr)"), ("fixest", "var(--fx)"), ("pyfixest", "var(--pf)"), ("duckreg-map", "var(--map)")]

    for gi, (label, data) in enumerate(panel_b_rows):
        gy = grid_top + 4 + gi * group_h
        parts.append(f'  <text x="{b_left - 8}" y="{gy + 28}" text-anchor="end" class="label">{html.escape(label)}</text>')
        for pi, (pkg, color) in enumerate(b_pkgs):
            py = gy + pi * (bar_h + 2)
            st, ws = data.get(pkg, ("missing", math.nan))
            if st == "success" and not math.isnan(ws):
                x_end = _log_x(ws)
                parts.append(f'  <rect x="{b_left}" y="{py:.1f}" width="{max(2.0, x_end - b_left):.1f}" height="{bar_h}" rx="2" fill="{color}"/>')
                parts.append(f'  <text x="{x_end + 4:.1f}" y="{py + 9.2:.1f}" class="val">{_fmt_sec(ws)}</text>')
            else:
                tag = "FAIL (exc)" if pkg == "pyfixest" else "FAIL (no conv)"
                parts.append(f'  <rect x="{b_left}" y="{py:.1f}" width="66" height="{bar_h}" rx="2" class="cell-fail"/>')
                parts.append(f'  <text x="{b_left + 4}" y="{py + 9.0:.1f}" class="cell-fail-t">{tag}</text>')

    # =========================================================================
    # PANEL C: Parquet Peak Memory (GB) & Wall Time (bottom-right)
    # =========================================================================
    cx, cy, cw, ch = 504, 312, 452, 336
    parts.append(f'  <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="8" fill="var(--panel-bg)" stroke="var(--border)" stroke-width="1"/>')
    parts.append(f'  <text x="{cx + 14}" y="{cy + 22}" class="panel-title">C. Parquet Peak Memory &amp; Runtime (std-parquet-v06)</text>')
    parts.append(f'  <text x="{cx + 14}" y="{cy + 37}" class="panel-sub">1.6×–8.4× less RAM than pyfixest · labels: GiB (wall time)</text>')

    c_left = cx + 136
    c_right = cx + cw - 102
    c_span = c_right - c_left
    max_gb = 20.0

    def _lin_x(gb: float) -> float:
        return c_left + max(0.0, min(1.0, gb / max_gb)) * c_span

    c_top = cy + 54
    c_bot = cy + ch - 34
    for tick in (0, 5, 10, 15, 20):
        tx = _lin_x(tick)
        parts.append(f'  <line x1="{tx:.1f}" y1="{c_top}" x2="{tx:.1f}" y2="{c_bot}" stroke="var(--grid)" stroke-width="1" stroke-dasharray="2,2"/>')
        parts.append(f'  <text x="{tx:.1f}" y="{c_bot + 14}" text-anchor="middle" class="small">{tick} GiB</text>')

    c_group_h = (c_bot - c_top - 8) / len(panel_c_rows)
    c_bar_h = 13
    c_pkgs = [("duckreg", "var(--dr)"), ("fixest", "var(--fx)"), ("pyfixest", "var(--pf)")]

    for gi, (label, data) in enumerate(panel_c_rows):
        gy = c_top + 6 + gi * c_group_h
        parts.append(f'  <text x="{c_left - 8}" y="{gy + 25}" text-anchor="end" class="label">{html.escape(label)}</text>')
        for pi, (pkg, color) in enumerate(c_pkgs):
            py = gy + pi * (c_bar_h + 3)
            gb, ws = data[pkg]
            x_end = _lin_x(gb)
            parts.append(f'  <rect x="{c_left}" y="{py:.1f}" width="{max(2.0, x_end - c_left):.1f}" height="{c_bar_h}" rx="2" fill="{color}"/>')
            parts.append(f'  <text x="{x_end + 4:.1f}" y="{py + 10.2:.1f}" class="val">{gb:.1f} GiB ({_fmt_sec(ws)})</text>')

    # Footer
    parts.append(
        f'  <text x="24" y="{H - 16}" class="footer">sciCORE HPC runs: std-parquet-v06 (28 scenarios, 504/504 valid), ooc-20261209 (100M, 2–192 GB), demean-night (hard FE). Script: benchmarks/make_readme_figure.py</text>'
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    svg = build_svg(args.runs_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg, encoding="utf-8")
    print(f"Wrote {args.out} ({len(svg):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
