"""Generate the comparison tables from measured values and native status codes."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
NAMES = {
    "helstrom": "Helstrom",
    "chi2comb_tight": "Davies",
    "pan_default": "Pan",
    "imhof_tight": "Local Imhof",
}


def format_result(record, *, timing=False):
    if record["native_code"] or record["rel_err"] is None:
        return f"flag {record['native_code']}"
    if record["prob"] == 0:
        return "zero"
    if timing:
        t = record["timing"]
        return f"{t['median_us']:.1f} ({t['iqr_lo_us']:.1f} to {t['iqr_hi_us']:.1f})"
    return f"{record['rel_err']:.2g}"


def table(rows, timing=False):
    methods = [key for key in NAMES if key in rows[0]["solvers"]]
    header = ["Case", "Reference p", *(NAMES[key] for key in methods)]
    lines = [" | ".join(header), " | ".join(["---"] + ["---:"] * (len(header) - 1))]
    for row in rows:
        values = [format_result(row["solvers"][key], timing=timing) for key in methods]
        lines.append(
            " | ".join([f"`{row['point_id']}`", f"{row['reference']['prob']:.6g}", *values])
        )
    return "\n".join(lines)


def render_markdown(data):
    observed, sweep = data["panel_a_observed"], data["panel_b_tail_sweep"]
    sources = [
        f"* [{key}]({item['url']})"
        for group in data["provenance"].values()
        for key, item in group.items()
    ]
    return f"""# Durbin Watson benchmark

How much correlation is left between consecutive regression residuals? Each observed row uses
the sum of squared successive differences divided by the residual sum of squares. A small value
is evidence against the chosen model of independent normal errors with equal variance. These
are benchmark regressions. The design is treated as fixed and causal conclusions would require
further analysis.

## Observed lower tails

Cells give relative error against a [numerical reference](reference.py) at the same floating
point input. The word zero means the method returned probability zero. A flag means a native error,
an integration warning or an invalid probability. See the [full results](results.json) for the
actual return values, diagnostics, additional tolerances, solver versions and model formulas.

{table(observed)}

## Timings in microseconds

Each entry is the median and interquartile range across {data["environment"]["timing_samples"]}
batches. Timings include the [Python wrappers](solvers.py) and exclude regression fitting and
eigenvalue calculation. The results file retains times even for flagged or zero results.

{table(observed, timing=True)}

## Method

The [reduction](datasets.py) projects the matrix of first differences squared onto the residual
subspace. For eigenvalues λᵢ and observed statistic d, the lower tail is the probability that
Σᵢ (λᵢ − d) Zᵢ² ≤ 0 for independent standard normal variables Zᵢ. Negating the weights gives the
upper tail. The [reference](reference.py) evaluates the shifted inversion integral with mpmath.
It checks stability using an unshifted Imhof integral on smaller cases or a second precision
on larger ones. The latter is a convergence check on the same integral.

[Davies](https://github.com/limix/chi2comb/tree/0.0.3) uses the chi2comb C implementation with
an absolute tolerance of 10⁻¹² and a limit of 100,000. A zero result can meet that tolerance.
Pan calls the Fortran routine from [lmtest](https://cran.r-project.org/package=lmtest) with
15 iterations directly. For 100 or more observations the R wrapper normally uses a normal
approximation, so these rows test the underlying routine outside its default range.
Local Imhof uses SciPy quadrature with absolute and relative tolerances of 10⁻¹³.

## Sensitivity checks

These thresholds were chosen for numerical testing. They use the measured designs but do
not represent observed residuals. The [results](results.json) give d and the tail direction.

{table(sweep)}

## Sources and reproduction

{chr(10).join(sources)}

Run these commands from the repository root with a C compiler and optionally gfortran.
The first command downloads and verifies [pinned inputs](provenance.py).

```bash
uv run python -m benchmarks.serial.run_benchmark
uv run python -m benchmarks.serial.render_report
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=HERE / "results.json")
    parser.add_argument("--out", type=Path, default=HERE / "REPORT.md")
    args = parser.parse_args()
    args.out.write_text(render_markdown(json.loads(args.json.read_text())))


if __name__ == "__main__":
    main()
