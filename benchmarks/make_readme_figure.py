#!/usr/bin/env python3
"""Generate docs/img/benchmark-speed.svg directly from saved sciCORE benchmark CSVs.

Produces a minimal, transparent-canvas, GitHub light/dark-safe 2-panel SVG:
  Left:  100M-row memory-cap survival tracks (192 -> 2 GB) for omnireg, fixest, pyfixest
  Right: Peak RAM (GiB) & wall time on 100M and 10M Parquet workloads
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


def _fmt_time(sec: float) -> str:
    if sec >= 300:
        return f"{sec / 60:.0f}m"
    if sec >= 10:
        return f"{sec:.0f}s"
    return f"{sec:.1f}s"


def build_svg(
    runs_dir: Path,
    *,
    std_csv: str = "standard-parquet-v091/results.csv",
    ooc_csv: str = "ooc-v091/results.csv",
    version: str = "v0.9.1",
) -> str:
    std = pd.read_csv(runs_dir / std_csv)
    ooc = pd.read_csv(runs_dir / ooc_csv)

    caps = [192, 32, 16, 8, 4, 2]
    ooc_lookup: dict[tuple[str, str, int, str], tuple[str, float, float]] = {}
    for (tr, mod, cap, pkg), grp in ooc.groupby(["track", "model", "memory_gb", "package"]):
        ooc_lookup[(str(tr), str(mod), int(cap), str(pkg))] = (
            str(grp["status"].iloc[0]),
            float(grp["wall_seconds"].median()) if grp["wall_seconds"].notna().any() else math.nan,
            float(grp["peak_rss_mb"].median()) / 1024.0 if grp["peak_rss_mb"].notna().any() else math.nan,
        )

    dr_ooc = ooc[ooc["package"] == "omnireg"]
    if len(dr_ooc) != 30 or (dr_ooc["status"] != "success").any():
        raise ValueError(f"Expected 30/30 successful omnireg OOC runs, got {dr_ooc['status'].value_counts().to_dict()}")

    ooc_models = [
        ("Pooled", "ooc_low_fe", "pooled"),
        ("2-FE", "ooc_low_fe", "fe"),
        ("2SLS", "ooc_low_fe", "iv"),
    ]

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
        for pkg in ("omnireg", "fixest", "pyfixest"):
            p = sub[sub["package"] == pkg]
            if p.empty:
                raise ValueError(f"Missing std-parquet slice for {pkg}: {(track, model, n, k, vcov, threads)}")
            out[pkg] = (
                float(p["peak_rss_mb"].median()) / 1024.0,
                float(p["wall_seconds"].median()),
            )
        return out

    row_100m: dict[str, tuple[float, float]] = {}
    for pkg in ("omnireg", "fixest", "pyfixest"):
        st, ws, rss = ooc_lookup[("ooc_low_fe", "pooled", 192, pkg)]
        if st != "success" or math.isnan(ws) or math.isnan(rss):
            raise ValueError(f"Missing 100M pooled 192 GB entry for {pkg}")
        row_100m[pkg] = (rss, ws)

    rows_10m = [
        ("10M Pooled", _std_slice("scaling", "pooled", 10_000_000, 5, "HC1", 1)),
        ("10M 2-FE", _std_slice("threading", "fe", 10_000_000, 5, "CRV1", 4)),
        ("10M 2SLS", _std_slice("threading", "iv", 10_000_000, 5, "CRV1", 4)),
    ]

    # -------------------------------------------------------------------------
    # Geometry & Apple-inspired typography / color hierarchy
    # Transparent canvas adapts cleanly to GitHub light, dark, and dimmed themes
    # -------------------------------------------------------------------------
    W, H = 880, 384
    pkgs = [("omnireg", "var(--dr)"), ("fixest", "var(--fx)"), ("pyfixest", "var(--pf)")]

    parts: list[str] = []
    parts.append(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="title desc">
  <title id="title">omnireg {html.escape(version)} benchmarks</title>
  <desc id="desc">Comparison of omnireg, R fixest, and pyfixest on 100M-row memory-cap survival down to 2 GB and peak memory usage on 10M-100M Parquet datasets.</desc>
  <style>
    :root {{
      --ink: #1d1d1f;
      --secondary: #6e6e73;
      --tertiary: #86868b;
      --hairline: rgba(0, 0, 0, 0.08);
      --track-empty: rgba(0, 0, 0, 0.11);
      --ooc-tint: rgba(0, 122, 255, 0.055);
      --dr: #007aff;
      --fx: #636366;
      --pf: #b4b4ba;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --ink: #f5f5f7;
        --secondary: #a1a1a6;
        --tertiary: #6e6e73;
        --hairline: rgba(255, 255, 255, 0.09);
        --track-empty: rgba(255, 255, 255, 0.16);
        --ooc-tint: rgba(10, 132, 255, 0.09);
        --dr: #0a84ff;
        --fx: #98989d;
        --pf: #5c5c63;
      }}
    }}
    text {{
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Helvetica Neue", Helvetica, Arial, sans-serif;
      fill: var(--ink);
      font-variant-numeric: tabular-nums;
    }}
    .h1 {{ font-size: 16px; font-weight: 600; letter-spacing: -0.022em; }}
    .sub {{ font-size: 11.5px; font-weight: 400; fill: var(--secondary); letter-spacing: -0.005em; }}
    .row-lbl {{ font-size: 12px; font-weight: 500; letter-spacing: -0.01em; }}
    .tick {{ font-size: 10px; font-weight: 500; fill: var(--tertiary); letter-spacing: 0.01em; }}
    .cap-hdr {{ font-size: 10.5px; font-weight: 500; fill: var(--secondary); }}
    .val-dr {{ font-size: 11px; font-weight: 600; fill: var(--dr); letter-spacing: -0.01em; }}
    .val {{ font-size: 11px; font-weight: 500; fill: var(--secondary); letter-spacing: -0.01em; }}
    .val-t {{ font-size: 10.5px; font-weight: 400; fill: var(--tertiary); }}
    .legend {{ font-size: 11.5px; font-weight: 500; fill: var(--secondary); }}
    .legend-dr {{ font-size: 11.5px; font-weight: 600; fill: var(--ink); }}
    .note {{ font-size: 10px; font-weight: 400; fill: var(--tertiary); }}
  </style>

  <!-- Shared Legend (flush right) -->
  <g transform="translate(652, 16)">
    <circle cx="5" cy="5" r="4.5" fill="var(--dr)"/>
    <text x="15" y="9" class="legend-dr">omnireg</text>
    <circle cx="84" cy="5" r="4.5" fill="var(--fx)"/>
    <text x="94" y="9" class="legend">fixest</text>
    <circle cx="148" cy="5" r="4.5" fill="var(--pf)"/>
    <text x="158" y="9" class="legend">pyfixest</text>
  </g>
''')

    # =========================================================================
    # LEFT: 100M rows — Memory-cap survival tracks (192 -> 2 GB)
    # =========================================================================
    lx0 = 16
    parts.append(f'  <text x="{lx0}" y="26" class="h1">Runs below RAM</text>')
    parts.append(f'  <text x="{lx0}" y="44" class="sub">100M rows (7.5 GiB Parquet) · memory cap</text>')

    # 6 cap columns cleanly spaced
    cap_x0, cap_x1 = 96.0, 358.0
    cap_xs = {cap: cap_x0 + i * (cap_x1 - cap_x0) / (len(caps) - 1) for i, cap in enumerate(caps)}
    ooc_split_x = 0.5 * (cap_xs[8] + cap_xs[4])

    hdr_y = 76
    top_y = 92
    bot_y = 338

    # Subtle blue-tinted region where cap < 7.5 GiB data size (4 GB & 2 GB)
    parts.append(
        f'  <rect x="{ooc_split_x:.1f}" y="{hdr_y - 16}" width="{cap_x1 + 52 - ooc_split_x:.1f}" '
        f'height="{bot_y - (hdr_y - 16) + 8}" rx="8" fill="var(--ooc-tint)"/>'
    )

    # Cap column headers & whisper-thin vertical hairlines
    for cap in caps:
        cx = cap_xs[cap]
        lbl = f"{cap} GB" if cap in (192, 2) else str(cap)
        cls = "cap-hdr" if cap > 4 else "cap-hdr"
        extra_style = ' style="fill:var(--dr);font-weight:600"' if cap <= 4 else ""
        parts.append(f'  <text x="{cx:.1f}" y="{hdr_y}" text-anchor="middle" class="{cls}"{extra_style}>{lbl}</text>')
        parts.append(
            f'  <line x1="{cx:.1f}" y1="{hdr_y + 10}" x2="{cx:.1f}" y2="{bot_y}" '
            f'stroke="var(--hairline)" stroke-width="1"/>'
        )

    # 3 model groups (Pooled, 2-FE, 2SLS)
    grp_step = 82
    track_gap = 18
    for gi, (label, track, model) in enumerate(ooc_models):
        gy = top_y + 18 + gi * grp_step
        if gi > 0:
            parts.append(
                f'  <line x1="{lx0}" y1="{gy - 22}" x2="{cap_x1 + 52:.1f}" y2="{gy - 22}" '
                f'stroke="var(--hairline)" stroke-width="1"/>'
            )
        # Centered group label on left
        parts.append(f'  <text x="{lx0}" y="{gy + track_gap + 4}" class="row-lbl">{html.escape(label)}</text>')

        for pi, (pkg, color) in enumerate(pkgs):
            py = gy + pi * track_gap
            ok_caps = [
                cap for cap in caps
                if ooc_lookup[(track, model, cap, pkg)][0] == "success"
            ]
            # Background empty cap pinpricks (communicate OOM quietly)
            for cap in caps:
                if cap not in ok_caps:
                    parts.append(f'  <circle cx="{cap_xs[cap]:.1f}" cy="{py:.1f}" r="1.9" fill="var(--track-empty)"/>')

            if ok_caps:
                x_start = cap_xs[ok_caps[0]]
                x_end = cap_xs[ok_caps[-1]]
                bar_h = 8.0 if pkg == "omnireg" else 7.2
                r = bar_h / 2.0
                if len(ok_caps) > 1:
                    parts.append(
                        f'  <rect x="{x_start - r:.1f}" y="{py - r:.1f}" '
                        f'width="{(x_end - x_start) + bar_h:.1f}" height="{bar_h:.1f}" '
                        f'rx="{r:.1f}" fill="{color}"/>'
                    )
                else:
                    parts.append(f'  <circle cx="{x_start:.1f}" cy="{py:.1f}" r="{r + 0.4:.1f}" fill="{color}"/>')

                # Quiet time label only on omnireg at 2 GB
                if pkg == "omnireg":
                    ws = ooc_lookup[(track, model, ok_caps[-1], pkg)][1]
                    parts.append(
                        f'  <text x="{x_end + 12:.1f}" y="{py + 3.8:.1f}" class="val-dr">{_fmt_time(ws)}</text>'
                    )

    zone_cx = 0.5 * (ooc_split_x + (cap_x1 + 52))
    parts.append(f'  <text x="{zone_cx:.1f}" y="{bot_y + 22}" text-anchor="middle" class="note" style="fill:var(--dr)">&lt; data size</text>')
    parts.append(
        f'  <circle cx="{lx0 + 3}" cy="{bot_y + 18.5}" r="1.9" fill="var(--track-empty)"/>'
        f'  <text x="{lx0 + 10}" y="{bot_y + 22}" class="note">OOM</text>'
    )

    # Quiet vertical hairline separating left & right
    parts.append(f'  <line x1="436" y1="62" x2="436" y2="346" stroke="var(--hairline)" stroke-width="1"/>')

    # =========================================================================
    # RIGHT: Peak memory (GiB) & wall time
    # =========================================================================
    rx0 = 462
    parts.append(f'  <text x="{rx0}" y="26" class="h1">Peak memory</text>')
    parts.append(f'  <text x="{rx0}" y="44" class="sub">Parquet · GiB and wall time</text>')

    b_left = 556.0
    b_right = 776.0
    b_span = b_right - b_left
    bar_h = 9.0
    bar_gap = 6.0

    # --- 100M Pooled (0..60 GiB) ---
    s1_top = 80.0
    s1_bot = s1_top + 3 * bar_h + 2 * bar_gap + 10
    max_100 = 60.0
    for tick in (0, 20, 40, 60):
        tx = b_left + (tick / max_100) * b_span
        parts.append(f'  <line x1="{tx:.1f}" y1="{s1_top - 4}" x2="{tx:.1f}" y2="{s1_bot}" stroke="var(--hairline)" stroke-width="1"/>')
        lbl = f"{tick} GiB" if tick == 60 else str(tick)
        parts.append(f'  <text x="{tx:.1f}" y="{s1_bot + 13}" text-anchor="middle" class="tick">{lbl}</text>')

    parts.append(f'  <text x="{b_left - 12:.1f}" y="{s1_top + 23:.1f}" text-anchor="end" class="row-lbl">100M Pooled</text>')
    for pi, (pkg, color) in enumerate(pkgs):
        py = s1_top + 2 + pi * (bar_h + bar_gap)
        gb, ws = row_100m[pkg]
        w_bar = max(4.0, (gb / max_100) * b_span)
        parts.append(f'  <rect x="{b_left:.1f}" y="{py:.1f}" width="{w_bar:.1f}" height="{bar_h:.1f}" rx="{bar_h / 2:.1f}" fill="{color}"/>')
        vcls = "val-dr" if pkg == "omnireg" else "val"
        gb_txt = f"{gb:.1f} GiB" if pkg == "omnireg" else f"{gb:.1f}"
        parts.append(
            f'  <text x="{b_left + w_bar + 7:.1f}" y="{py + 8.0:.1f}" class="{vcls}">{gb_txt}'
            f'<tspan class="val-t">  {_fmt_time(ws)}</tspan></text>'
        )

    # Hairline between 100M and 10M scales
    div_y = s1_bot + 26
    parts.append(f'  <line x1="{rx0}" y1="{div_y:.1f}" x2="{W - 16}" y2="{div_y:.1f}" stroke="var(--hairline)" stroke-width="1"/>')

    # --- 10M suite (0..20 GiB) ---
    s2_top = div_y + 18
    s2_bot = bot_y
    max_10 = 20.0
    for tick in (0, 5, 10, 15, 20):
        tx = b_left + (tick / max_10) * b_span
        parts.append(f'  <line x1="{tx:.1f}" y1="{s2_top - 4}" x2="{tx:.1f}" y2="{s2_bot}" stroke="var(--hairline)" stroke-width="1"/>')
        lbl = f"{tick} GiB" if tick == 20 else str(tick)
        parts.append(f'  <text x="{tx:.1f}" y="{s2_bot + 14}" text-anchor="middle" class="tick">{lbl}</text>')

    grp_h_10 = (s2_bot - s2_top) / len(rows_10m)
    for gi, (label, data) in enumerate(rows_10m):
        gy = s2_top + 4 + gi * grp_h_10
        parts.append(f'  <text x="{b_left - 12:.1f}" y="{gy + 22:.1f}" text-anchor="end" class="row-lbl">{html.escape(label)}</text>')
        for pi, (pkg, color) in enumerate(pkgs):
            py = gy + pi * (bar_h + bar_gap)
            gb, ws = data[pkg]
            w_bar = max(4.0, (gb / max_10) * b_span)
            parts.append(f'  <rect x="{b_left:.1f}" y="{py:.1f}" width="{w_bar:.1f}" height="{bar_h:.1f}" rx="{bar_h / 2:.1f}" fill="{color}"/>')
            vcls = "val-dr" if pkg == "omnireg" else "val"
            gb_txt = f"{gb:.1f} GiB" if pkg == "omnireg" else f"{gb:.1f}"
            parts.append(
                f'  <text x="{b_left + w_bar + 7:.1f}" y="{py + 8.0:.1f}" class="{vcls}">{gb_txt}'
                f'<tspan class="val-t">  {_fmt_time(ws)}</tspan></text>'
            )

    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--std-csv", default="standard-parquet-v091/results.csv")
    parser.add_argument("--ooc-csv", default="ooc-v091/results.csv")
    parser.add_argument("--version", default="v0.9.1")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    svg = build_svg(
        args.runs_dir,
        std_csv=args.std_csv,
        ooc_csv=args.ooc_csv,
        version=args.version,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg, encoding="utf-8")
    print(f"Wrote {args.out} ({len(svg):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
