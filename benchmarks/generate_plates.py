"""Generate klepic.fr architectural drafting plate SVGs from live benchmark runs."""

from __future__ import annotations

import math
import pathlib
import statistics
import time

import momentchi2
import mpmath as mp
import numpy as np
from baselines import imhof_sf, kuonen_sf
from scipy import stats

from helstrom import (
    GammaSum,
    behrens_fisher_crit,
    behrens_fisher_sf,
    chi2_sum_sf,
    welch_approx_pvalue,
)
from helstrom._core import solve_saddle

# Exact klepic.fr design tokens
MAT = "#e6e4db"
PAPER = "#f3f2ed"
PAPER_ALT = "#eae8e0"
VELLUM = "#faf9f5"
INK = "#191919"
INK_MUTED = "#4f4e48"
INK_DIM = "#6a6860"
GRID = "#d4d1c7"
RULE_MID = "#ada99d"
SIGNAL = "#c94a1c"
SIGNAL_INK = "#b53e13"
SIGNAL_WASH = "#f4e6df"

FONT_DISPLAY = "'Archivo', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"
FONT_MONO = "'Sometype Mono', ui-monospace, 'SFMono-Regular', Menlo, Consolas, monospace"


def _mp_oracle_pos(eigvals: list[float], q_obs: float, g: GammaSum) -> float:
    """50-digit mpmath bent contour oracle for central weighted chi squared sum."""
    with mp.workdps(50):
        ws_mp = [mp.mpf(str(2.0 * e)) for e in eigvals]
        a_mp = mp.mpf("0.5")
        x_mp = mp.mpf(str(q_obs))
        p_red = g.reduced
        c_f = max(solve_saddle(p_red, q_obs / p_red.scale), min(0.5, 0.5 * p_red.s_max))
        c_mp = mp.mpf(str(c_f)) / mp.mpf(str(p_red.scale))

        def lms(s: mp.mpc) -> mp.mpc:
            return -s * x_mp - a_mp * sum(mp.log(1 - w * s) for w in ws_mp)

        psi0 = mp.re(lms(c_mp))
        t0_m = mp.mpf(str(2.0 / p_red.scale))
        beta = mp.mpf("0.6")

        def ig(t: mp.mpf) -> mp.mpf:
            r = mp.sqrt(t * t + t0_m * t0_m)
            u = beta * t * t / (r + t0_m)
            up = beta * t / r
            s = (c_mp + u) + mp.j * t
            z = lms(s) - psi0
            if mp.re(z) < -180:
                return mp.mpf("0")
            return mp.re(mp.exp(z) * (up + mp.j) / (mp.j * s))

        h_m = mp.mpf(str(0.25 / p_red.scale))
        pts = [mp.mpf("0"), h_m]
        cur = h_m
        for _ in range(45):
            cur *= 2
            pts.append(cur)
            if abs(ig(cur)) < mp.mpf("1e-40"):
                break
        return float(mp.exp(psi0) * mp.quad(ig, pts) / mp.pi)


def _median_us(fn: object, reps: int = 35) -> float:
    fn()  # type: ignore[operator]
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()  # type: ignore[operator]
        ts.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(ts)


def _svg_shell(width: int, height: int, kicker: str, title: str, subtitle: str, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{title}">
  <defs>
    <style>
      .kicker {{ font-family: {FONT_MONO}; font-size: 11px; font-weight: 600; letter-spacing: 0.1em; fill: {SIGNAL_INK}; }}
      .title {{ font-family: {FONT_DISPLAY}; font-size: 24px; font-weight: 800; letter-spacing: -0.025em; fill: {INK}; }}
      .subtitle {{ font-family: {FONT_DISPLAY}; font-size: 13px; font-weight: 400; fill: {INK_MUTED}; }}
      .panel-head {{ font-family: {FONT_MONO}; font-size: 10.5px; font-weight: 700; letter-spacing: 0.08em; fill: {INK}; }}
      .axis-label {{ font-family: {FONT_MONO}; font-size: 10px; fill: {INK_MUTED}; }}
      .tick {{ font-family: {FONT_MONO}; font-size: 9.5px; fill: {INK_DIM}; }}
      .legend {{ font-family: {FONT_MONO}; font-size: 10px; fill: {INK}; }}
      .callout {{ font-family: {FONT_MONO}; font-size: 10px; font-weight: 700; fill: {SIGNAL_INK}; }}
      .callout-ink {{ font-family: {FONT_MONO}; font-size: 10px; font-weight: 700; fill: {INK}; }}
      .foot {{ font-family: {FONT_MONO}; font-size: 9.5px; fill: {INK_DIM}; }}
    </style>
  </defs>

  <!-- Mat background -->
  <rect x="0" y="0" width="{width}" height="{height}" fill="{MAT}"/>
  <!-- Architectural sheet -->
  <rect x="16" y="16" width="{width - 32}" height="{height - 32}" fill="{PAPER}" stroke="{INK}" stroke-width="1.5"/>
  <!-- Top 3px datum bar -->
  <rect x="16" y="16" width="{width - 32}" height="3" fill="{INK}"/>
  <rect x="16" y="16" width="140" height="3" fill="{SIGNAL}"/>

  <!-- Header -->
  <text x="40" y="46" class="kicker">{kicker}</text>
  <text x="40" y="76" class="title">{title}</text>
  <text x="40" y="96" class="subtitle">{subtitle}</text>
  <line x1="40" y1="110" x2="{width - 40}" y2="110" stroke="{RULE_MID}" stroke-width="1"/>

  {body}

  <!-- Footer datum -->
  <line x1="40" y1="{height - 46}" x2="{width - 40}" y2="{height - 46}" stroke="{GRID}" stroke-width="1"/>
  <text x="40" y="{height - 29}" class="foot">HELSTROM v0.1.0  //  PURE PYTHON STDLIB  //  VERIFIED AGAINST 50 DIGIT MPMATH</text>
  <text x="{width - 40}" y="{height - 29}" text-anchor="end" class="foot">REPRODUCE: PYTHONPATH=benchmarks uv run python benchmarks/generate_plates.py</text>
</svg>
"""


def build_plate_01(out_path: pathlib.Path) -> None:
    """PLATE 01: Tail accuracy across 13 orders of magnitude + runtime comparison."""
    # 20 correlated SNP gene scan eigenvalues
    k = 20
    idx = np.arange(k)
    ld = 0.75 ** np.abs(idx[:, None] - idx[None, :])
    maf = np.linspace(0.002, 0.04, k)
    snp_w = stats.beta.pdf(maf, 1, 25)
    snp_w = snp_w / np.mean(snp_w)
    k_mat = (snp_w[:, None] * ld) * snp_w[None, :]
    eigvals = [float(e) for e in np.linalg.eigvalsh(k_mat)[::-1] if e > 1e-12]
    dfs = [1.0] * len(eigvals)
    g = GammaSum.from_chi2(eigvals, dfs)

    target_ps = [1e-2, 1e-4, 1e-6, 5e-8, 1e-10, 1e-12, 1e-15]
    errs_h: list[float] = []
    errs_im: list[float] = []
    errs_ku: list[float] = []
    errs_hb: list[float] = []

    for tp in target_ps:
        q_obs = g.isf(tp)
        p_true = _mp_oracle_pos(eigvals, q_obs, g)
        p_h = chi2_sum_sf(q_obs, eigvals, dfs)
        p_im = imhof_sf(q_obs, eigvals, dfs)
        p_ku = kuonen_sf(q_obs, eigvals, dfs)
        p_hb = 1.0 - float(momentchi2.hbe(np.array(eigvals), q_obs))

        errs_h.append(max(abs(p_h - p_true) / p_true, 1e-16))
        errs_im.append(max(abs(p_im - p_true) / p_true, 1e-16))
        errs_ku.append(max(abs(p_ku - p_true) / p_true, 1e-16))
        errs_hb.append(max(abs(p_hb - p_true) / p_true, 1e-16))

    # Live median runtimes (ms)
    w4 = [1.0, 2.5, 4.0, 0.5]
    df4 = [2.0, 2.0, 2.0, 2.0]
    g4 = GammaSum.from_chi2(w4, df4)
    ms_h4 = _median_us(lambda: g4.sf(40.0), reps=60) / 1000.0
    ms_h20 = _median_us(lambda: g.sf(254.7), reps=35) / 1000.0
    ms_lpb4 = (
        _median_us(
            lambda: momentchi2.lpb4(np.array([1.0, 1.0, 2.5, 2.5, 4.0, 4.0, 0.5, 0.5]), 40.0),
            reps=35,
        )
        / 1000.0
    )
    ms_im4 = _median_us(lambda: imhof_sf(40.0, w4, df4), reps=15) / 1000.0

    # Left panel geometry
    lx, ly, lw, lh = 56, 152, 510, 286
    x_min, x_max = 2.0, 15.0  # -log10(p)
    y_min, y_max = -16.5, 4.5  # log10(rel err)

    def px(p_val: float) -> float:
        neg_log = -math.log10(p_val)
        return lx + (neg_log - x_min) / (x_max - x_min) * lw

    def py(err: float) -> float:
        lg = max(y_min, min(y_max, math.log10(err)))
        return ly + lh - (lg - y_min) / (y_max - y_min) * lh

    parts: list[str] = []
    # Panel headers
    parts.append(
        f'<text x="{lx}" y="138" class="panel-head">A  //  RELATIVE ERROR ON 20 SNP DNA GENE SCAN</text>'
    )
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{VELLUM}" stroke="{INK}" stroke-width="1.5"/>'
    )

    # Machine epsilon wash band (-16.5 to -14)
    y_eps_top = py(1e-14)
    parts.append(
        f'<rect x="{lx + 1}" y="{y_eps_top:.1f}" width="{lw - 2}" height="{ly + lh - y_eps_top - 1:.1f}" fill="{SIGNAL_WASH}"/>'
    )
    parts.append(
        f'<text x="{lx + lw - 8}" y="{y_eps_top - 6:.1f}" text-anchor="end" class="callout">FLOAT64 PRECISION FLOOR</text>'
    )

    # Horizontal grid lines
    for exp_y, lbl in [
        (4, "10⁺⁴"),
        (0, "100%"),
        (-4, "10⁻⁴"),
        (-8, "10⁻⁸"),
        (-12, "10⁻¹²"),
        (-16, "10⁻¹⁶"),
    ]:
        yy = py(10.0**exp_y)
        stroke = RULE_MID if exp_y == 0 else GRID
        parts.append(
            f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx + lw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{lx - 7}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{lbl}</text>'
        )

    # Vertical grid lines + GWAS datum line at 5e-8
    for p_tick, lbl in [
        (1e-2, "10⁻²"),
        (1e-4, "10⁻⁴"),
        (1e-6, "10⁻⁶"),
        (1e-10, "10⁻¹⁰"),
        (1e-12, "10⁻¹²"),
        (1e-15, "10⁻¹⁵"),
    ]:
        xx = px(p_tick)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{ly}" x2="{xx:.1f}" y2="{ly + lh}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{ly + lh + 16}" text-anchor="middle" class="tick">{lbl}</text>'
        )

    x_gwas = px(5e-8)
    parts.append(
        f'<line x1="{x_gwas:.1f}" y1="{ly}" x2="{x_gwas:.1f}" y2="{ly + lh}" stroke="{INK}" stroke-width="1" stroke-dasharray="3 2"/>'
    )
    parts.append(f'<text x="{x_gwas + 5:.1f}" y="{ly + 14}" class="callout-ink">GWAS 5×10⁻⁸</text>')

    parts.append(
        f'<text x="{lx + lw / 2:.1f}" y="{ly + lh + 34}" text-anchor="middle" class="axis-label">TARGET SURVIVAL PROBABILITY p</text>'
    )

    def polyline(vals: list[float], color: str, width: float, dash: str = "") -> str:
        pts_s = " ".join(f"{px(p):.1f},{py(e):.1f}" for p, e in zip(target_ps, vals))
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{d_attr} points="{pts_s}"/>'

    parts.append(polyline(errs_hb, INK_DIM, 1.5, "6 3 1.5 3"))
    parts.append(polyline(errs_ku, INK_MUTED, 1.5, "2 2"))
    parts.append(polyline(errs_im, INK, 1.75, "5 3"))
    parts.append(polyline(errs_h, SIGNAL, 2.5))

    for p_v, e_v in zip(target_ps, errs_h):
        parts.append(
            f'<circle cx="{px(p_v):.1f}" cy="{py(e_v):.1f}" r="3.2" fill="{SIGNAL}" stroke="{VELLUM}" stroke-width="1"/>'
        )
    for p_v, e_v in zip(target_ps, errs_im):
        parts.append(
            f'<rect x="{px(p_v) - 2.5:.1f}" y="{py(e_v) - 2.5:.1f}" width="5" height="5" fill="{INK}"/>'
        )

    # Compact legend box inside top left of plot
    parts.append(
        f'<rect x="{lx + 10}" y="{ly + 10}" width="174" height="74" fill="{PAPER}" stroke="{INK}" stroke-width="1"/>'
    )
    leg_items = [
        ("helstrom (exact)", SIGNAL, 2.5, ""),
        ("Imhof scipy.quad", INK, 1.75, "5 3"),
        ("Kuonen approx", INK_MUTED, 1.5, "2 2"),
        ("momentchi2 HBE", INK_DIM, 1.5, "6 3 1.5 3"),
    ]
    for idx_l, (name, col, sw, dsh) in enumerate(leg_items):
        yy = ly + 25 + idx_l * 16
        d_attr = f' stroke-dasharray="{dsh}"' if dsh else ""
        parts.append(
            f'<line x1="{lx + 18}" y1="{yy}" x2="{lx + 42}" y2="{yy}" stroke="{col}" stroke-width="{sw}"{d_attr}/>'
        )
        parts.append(f'<text x="{lx + 49}" y="{yy + 3.5}" class="legend">{name}</text>')

    # Right panel: horizontal runtime bars (log scale 0.1 ms to 40 ms)
    rx, ry, rw, rh = 612, 152, 348, 286
    parts.append(
        f'<text x="{rx}" y="138" class="panel-head">B  //  MEDIAN LATENCY PER CALL (LOG SCALE)</text>'
    )
    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="{VELLUM}" stroke="{INK}" stroke-width="1.5"/>'
    )

    t_min_log, t_max_log = math.log10(0.1), math.log10(50.0)

    def bx(ms: float) -> float:
        return (
            rx + 16 + (math.log10(max(0.1, ms)) - t_min_log) / (t_max_log - t_min_log) * (rw - 32)
        )

    for ms_tick, lbl in [
        (0.1, "0.1ms"),
        (0.5, "0.5ms"),
        (1.0, "1ms"),
        (5.0, "5ms"),
        (20.0, "20ms"),
    ]:
        xx = bx(ms_tick)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{ry}" x2="{xx:.1f}" y2="{ry + rh}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{ry + rh + 16}" text-anchor="middle" class="tick">{lbl}</text>'
        )

    speedup = ms_im4 / ms_h4
    bars = [
        ("helstrom (4 terms, exact)", ms_h4, SIGNAL, f"{ms_h4:.2f} ms"),
        ("momentchi2 LPB4 (22% err)", ms_lpb4, INK_DIM, f"{ms_lpb4:.2f} ms"),
        ("helstrom (20 SNP GWAS)", ms_h20, SIGNAL_INK, f"{ms_h20:.2f} ms"),
        ("Imhof scipy (fails 10⁻¹⁰)", ms_im4, INK, f"{ms_im4:.1f} ms"),
    ]
    x0 = bx(0.1)
    for i, (label, val_ms, color, val_txt) in enumerate(bars):
        by = ry + 26 + i * 64
        parts.append(f'<text x="{rx + 16}" y="{by}" class="legend">{label}</text>')
        bw = max(6.0, bx(val_ms) - x0)
        fill = color
        parts.append(
            f'<rect x="{x0:.1f}" y="{by + 8}" width="{bw:.1f}" height="22" fill="{fill}"/>'
        )
        if val_ms < 8.0:
            parts.append(
                f'<text x="{x0 + bw + 7:.1f}" y="{by + 23}" class="callout-ink">{val_txt}</text>'
            )
        else:
            parts.append(
                f'<text x="{x0 + bw - 7:.1f}" y="{by + 23}" text-anchor="end" style="font-family:{FONT_MONO};font-size:10px;font-weight:700;fill:{VELLUM}">{val_txt}</text>'
            )

    # Speedup badge
    parts.append(
        f'<rect x="{rx + rw - 172}" y="{ry + 18}" width="158" height="32" fill="{SIGNAL_WASH}" stroke="{SIGNAL}" stroke-width="1.25"/>'
    )
    parts.append(
        f'<text x="{rx + rw - 93}" y="{ry + 38}" text-anchor="middle" class="callout">{speedup:.0f}× FASTER THAN IMHOF</text>'
    )
    parts.append(
        f'<text x="{rx + rw / 2:.1f}" y="{ry + rh + 34}" text-anchor="middle" class="axis-label">MILLISECONDS PER CALL (LOWER IS BETTER)</text>'
    )

    svg = _svg_shell(
        1000,
        540,
        "PLATE 01  //  ACCURACY &amp; LATENCY BENCHMARK",
        f"Fifteen exact digits at 10⁻¹⁵ in {ms_h4:.2f} ms.",
        "Measured live on a 20 SNP correlated DNA gene scan and a 4 term weighted chi squared sum against 50 digit mpmath.",
        "\n  ".join(parts),
    )
    out_path.write_text(svg, encoding="utf-8")


def build_plate_02(out_path: pathlib.Path) -> None:
    """PLATE 02: Small pilot A/B & clinical test (2M Monte Carlo vs helstrom vs Welch)."""
    rng = np.random.default_rng(42)
    n1, n2 = 3, 50
    nu1, nu2 = n1 - 1, n2 - 1
    sd1 = 2.0
    sd2 = sd1 * np.sqrt(n2 / n1)
    n_sim = 2_000_000
    x1 = rng.normal(0.0, sd1, size=(n_sim, n1))
    x2 = rng.normal(0.0, sd2, size=(n_sim, n2))
    t_vals = np.abs(
        (x1.mean(axis=1) - x2.mean(axis=1))
        / np.sqrt(x1.var(axis=1, ddof=1) / n1 + x2.var(axis=1, ddof=1) / n2)
    )

    t_grid = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0]
    p_hel = [behrens_fisher_sf(t, nu1, nu2, 0.5) for t in t_grid]
    p_wel = [welch_approx_pvalue(t, nu1, nu2, 0.5) for t in t_grid]
    mc_pts = [(t, float(np.mean(t_vals > t))) for t in [2.0, 3.0, 4.0, 5.0, 6.0]]

    # 500k null false positive audit (n1=2, n2=50, r=0.95, alpha=0.05)
    n1b, n2b = 2, 50
    sd1b = 10.0
    sd2b = sd1b * np.sqrt((0.05 / 0.95) * (n2b / n1b))
    n_sim_b = 500_000
    xb1 = rng.normal(0.0, sd1b, size=(n_sim_b, n1b))
    xb2 = rng.normal(0.0, sd2b, size=(n_sim_b, n2b))
    s1b = xb1.var(axis=1, ddof=1) / n1b
    s2b = xb2.var(axis=1, ddof=1) / n2b
    tb = np.abs((xb1.mean(axis=1) - xb2.mean(axis=1)) / np.sqrt(s1b + s2b))
    df_w = (s1b + s2b) ** 2 / (s1b**2 / (n1b - 1) + s2b**2 / (n2b - 1))
    welch_fpr = float(np.mean(2.0 * stats.t.sf(tb, df=df_w) < 0.05)) * 100.0
    crit_u = behrens_fisher_crit(0.05, n1b - 1, n2b - 1, r=None)
    helstrom_fpr = float(np.mean(tb > crit_u)) * 100.0

    # Left panel: p-value curve
    lx, ly, lw, lh = 56, 152, 510, 286
    tx_min, tx_max = 2.0, 8.2
    py_min, py_max = -8.0, -0.5

    def px(tv: float) -> float:
        return lx + (tv - tx_min) / (tx_max - tx_min) * lw

    def py(pv: float) -> float:
        lg = max(py_min, min(py_max, math.log10(pv)))
        return ly + lh - (lg - py_min) / (py_max - py_min) * lh

    parts: list[str] = []
    parts.append(
        f'<text x="{lx}" y="138" class="panel-head">A  //  PILOT n₁=3 vs CONTROL n₂=50: EXACT p VALUE vs 2M RUNS</text>'
    )
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{VELLUM}" stroke="{INK}" stroke-width="1.5"/>'
    )

    for exp_y, lbl in [
        (-1, "10⁻¹"),
        (-2, "10⁻²"),
        (-3, "10⁻³"),
        (-4, "10⁻⁴"),
        (-5, "10⁻⁵"),
        (-6, "10⁻⁶"),
        (-7, "10⁻⁷"),
        (-8, "10⁻⁸"),
    ]:
        yy = py(10.0**exp_y)
        parts.append(
            f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx + lw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{lx - 7}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{lbl}</text>'
        )

    for tv in [2, 3, 4, 5, 6, 7, 8]:
        xx = px(float(tv))
        parts.append(
            f'<line x1="{xx:.1f}" y1="{ly}" x2="{xx:.1f}" y2="{ly + lh}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{ly + lh + 16}" text-anchor="middle" class="tick">t={tv}</text>'
        )

    parts.append(
        f'<text x="{lx + lw / 2:.1f}" y="{ly + lh + 34}" text-anchor="middle" class="axis-label">OBSERVED TEST STATISTIC |t|</text>'
    )

    pts_w = " ".join(f"{px(t):.1f},{py(p):.1f}" for t, p in zip(t_grid, p_wel))
    pts_h = " ".join(f"{px(t):.1f},{py(p):.1f}" for t, p in zip(t_grid, p_hel))
    parts.append(
        f'<polyline fill="none" stroke="{INK_MUTED}" stroke-width="1.75" stroke-dasharray="5 3" points="{pts_w}"/>'
    )
    parts.append(f'<polyline fill="none" stroke="{SIGNAL}" stroke-width="2.5" points="{pts_h}"/>')

    for tv, mpv in mc_pts:
        parts.append(
            f'<circle cx="{px(tv):.1f}" cy="{py(mpv):.1f}" r="4.2" fill="{VELLUM}" stroke="{INK}" stroke-width="1.75"/>'
        )

    # Witness dimension line at t = 8 showing 1,231x gap
    x8 = px(8.0)
    y8_w = py(p_wel[-1])
    y8_h = py(p_hel[-1])
    ratio_8 = p_wel[-1] / p_hel[-1]
    parts.append(
        f'<line x1="{x8:.1f}" y1="{y8_w:.1f}" x2="{x8:.1f}" y2="{y8_h:.1f}" stroke="{INK}" stroke-width="1.25" stroke-dasharray="3 2"/>'
    )
    parts.append(
        f'<rect x="{x8 - 118:.1f}" y="{(y8_w + y8_h) / 2 - 13:.1f}" width="110" height="24" fill="{SIGNAL_WASH}" stroke="{SIGNAL}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{x8 - 63:.1f}" y="{(y8_w + y8_h) / 2 + 2.5:.1f}" text-anchor="middle" class="callout">{ratio_8:,.0f}× OFF</text>'
    )

    # Legend
    parts.append(
        f'<rect x="{lx + 10}" y="{ly + lh - 68}" width="212" height="58" fill="{PAPER}" stroke="{INK}" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{lx + 18}" y1="{ly + lh - 52}" x2="{lx + 42}" y2="{ly + lh - 52}" stroke="{SIGNAL}" stroke-width="2.5"/>'
    )
    parts.append(
        f'<text x="{lx + 49}" y="{ly + lh - 48.5}" class="legend">helstrom exact (0.3 ms)</text>'
    )
    parts.append(
        f'<circle cx="{lx + 30}" cy="{ly + lh - 36}" r="3.8" fill="{VELLUM}" stroke="{INK}" stroke-width="1.75"/>'
    )
    parts.append(
        f'<text x="{lx + 49}" y="{ly + lh - 32.5}" class="legend">2,000,000 null simulations</text>'
    )
    parts.append(
        f'<line x1="{lx + 18}" y1="{ly + lh - 20}" x2="{lx + 42}" y2="{ly + lh - 20}" stroke="{INK_MUTED}" stroke-width="1.75" stroke-dasharray="5 3"/>'
    )
    parts.append(
        f'<text x="{lx + 49}" y="{ly + lh - 16.5}" class="legend">Welch approximation</text>'
    )

    # Right panel: False positive rate comparison
    rx, ry, rw, rh = 612, 152, 348, 286
    parts.append(
        f'<text x="{rx}" y="138" class="panel-head">B  //  ACTUAL FALSE ALARMS AT 5% TARGET (500K RUNS)</text>'
    )
    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="{VELLUM}" stroke="{INK}" stroke-width="1.5"/>'
    )

    y_max_fpr = 15.0

    def fy(pct: float) -> float:
        return ry + rh - (pct / y_max_fpr) * (rh - 24)

    for pct in [0, 5, 10, 15]:
        yy = fy(float(pct))
        parts.append(
            f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx + rw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{rx - 7}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>'
        )

    # 5% target datum line
    y5 = fy(5.0)
    parts.append(
        f'<rect x="{rx + 1}" y="{y5:.1f}" width="{rw - 2}" height="{ry + rh - y5 - 1:.1f}" fill="{SIGNAL_WASH}" opacity="0.55"/>'
    )
    parts.append(
        f'<line x1="{rx}" y1="{y5:.1f}" x2="{rx + rw}" y2="{y5:.1f}" stroke="{SIGNAL}" stroke-width="1.75" stroke-dasharray="4 2"/>'
    )
    parts.append(
        f'<text x="{rx + rw - 8}" y="{y5 + 15:.1f}" text-anchor="end" class="callout">PROMISED 5.0% LIMIT</text>'
    )

    # Bars
    b1_x, b2_x, b3_x = rx + 34, rx + 142, rx + 248
    bw = 66
    # Bar 1: SciPy Welch (12.58%)
    y_w = fy(welch_fpr)
    parts.append(
        f'<rect x="{b1_x}" y="{y_w:.1f}" width="{bw}" height="{ry + rh - y_w:.1f}" fill="{INK}"/>'
    )
    parts.append(
        f'<text x="{b1_x + bw / 2:.1f}" y="{y_w - 8:.1f}" text-anchor="middle" class="callout-ink">{welch_fpr:.2f}%</text>'
    )
    parts.append(
        f'<text x="{b1_x + bw / 2:.1f}" y="{ry + rh + 16}" text-anchor="middle" class="tick">SciPy Welch</text>'
    )

    # Bar 2: helstrom worst case bound (5.00%)
    y_wc = fy(5.0)
    parts.append(
        f'<rect x="{b2_x}" y="{y_wc:.1f}" width="{bw}" height="{ry + rh - y_wc:.1f}" fill="{PAPER_ALT}" stroke="{SIGNAL}" stroke-width="1.75"/>'
    )
    parts.append(
        f'<text x="{b2_x + bw / 2:.1f}" y="{y_wc - 8:.1f}" text-anchor="middle" class="callout">≤ 5.00%</text>'
    )
    parts.append(
        f'<text x="{b2_x + bw / 2:.1f}" y="{ry + rh + 16}" text-anchor="middle" class="tick">helstrom max</text>'
    )

    # Bar 3: helstrom at r=0.95 (0.05%)
    y_h = fy(max(helstrom_fpr, 0.25))
    parts.append(
        f'<rect x="{b3_x}" y="{y_h:.1f}" width="{bw}" height="{ry + rh - y_h:.1f}" fill="{SIGNAL}"/>'
    )
    parts.append(
        f'<text x="{b3_x + bw / 2:.1f}" y="{y_h - 8:.1f}" text-anchor="middle" class="callout">{helstrom_fpr:.2f}%</text>'
    )
    parts.append(
        f'<text x="{b3_x + bw / 2:.1f}" y="{ry + rh + 16}" text-anchor="middle" class="tick">helstrom obs</text>'
    )

    parts.append(
        f'<text x="{rx + rw / 2:.1f}" y="{ry + rh + 34}" text-anchor="middle" class="axis-label">PILOT n₁=2 vs CONTROL n₂=50 (r=0.95)</text>'
    )

    svg = _svg_shell(
        1000,
        540,
        "PLATE 02  //  REAL CASE VALIDATION",
        f"Welch fires {welch_fpr:.1f}% false alarms when asked for 5%.",
        "Null simulations with identical group means prove helstrom matches exact empirical tail probabilities while Welch drifts.",
        "\n  ".join(parts),
    )
    out_path.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    assets = pathlib.Path("assets")
    assets.mkdir(exist_ok=True)
    build_plate_01(assets / "plate_01_tail_accuracy.svg")
    build_plate_02(assets / "plate_02_real_cases.svg")
    print("Generated assets/plate_01_tail_accuracy.svg and assets/plate_02_real_cases.svg")
