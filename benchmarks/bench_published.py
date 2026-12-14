"""Cross check two statistical helpers with published observations."""

from math import isclose
from statistics import mean, variance

from scipy import stats

from helstrom import standardized_rate_ci, welch_t_test

# R datasets, PlantGrowth, in the order control, treatment 1, treatment 2.
PLANTS = [
    [4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14],
    [4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69],
    [6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26],
]

# SAS STDRATE example 110.1 uses five age groups for males, then five for females.
US = [
    30854207,
    40199647,
    40945028,
    19948630,
    6106351,
    29399168,
    38876268,
    41881451,
    22717040,
    10494416,
]
STATES = {
    "Alaska": (
        [37, 68, 206, 369, 556, 78, 181, 395, 555, 479],
        [81205, 93662, 108615, 35139, 5491, 77203, 85412, 100386, 32118, 7701],
    ),
    "Florida": (
        [1189, 2962, 10279, 26354, 42443, 906, 1234, 5630, 18309, 53489],
        [1505889, 1972157, 2197912, 1383533, 554632, 1445831, 1870430, 2246737, 1612270, 868838],
    ),
}


def check_plants() -> None:
    control = PLANTS[0]
    for i, group in enumerate(PLANTS[1:], 1):
        test = welch_t_test(
            mean(group), variance(group), len(group), mean(control), variance(control), len(control)
        )
        scipy_test = stats.ttest_ind(group, control, equal_var=False)
        scipy_p = scipy_test.pvalue
        min_df = min(len(group), len(control)) - 1
        comparisons = [
            (test.p_welch, scipy_p),
            (test.p_worst_case, 2 * stats.t.sf(abs(scipy_test.statistic), min_df)),
            (test.crit_welch, stats.t.isf(0.025, scipy_test.df)),
            (test.crit_worst_case, stats.t.isf(0.025, min_df)),
        ]
        if not all(isclose(a, b, rel_tol=1e-10) for a, b in comparisons):
            raise ArithmeticError(f"Welch mismatch for treatment {i}")
        print(
            f"PlantGrowth treatment {i} vs control   Welch {test.p_welch:.10g}   SciPy {scipy_p:.10g}"
        )


def check_rates() -> None:
    for state, (counts, exposures) in STATES.items():
        w = [1000 * p / sum(US) / n for p, n in zip(US, exposures, strict=True)]
        rate = sum(x * y for x, y in zip(w, counts, strict=True))
        if round(rate, 4) != {"Alaska": 8.0693, "Florida": 7.7342}[state]:
            raise ArithmeticError(f"Published rate mismatch for {state}")
        var = sum(x * x * y for x, y in zip(w, counts, strict=True))
        for method in ("fay_feuer", "tiwari"):
            result = standardized_rate_ci(counts, w, method=method)
            extra = max(w) if method == "fay_feuer" else mean(w)
            extra_var = max(w) ** 2 if method == "fay_feuer" else mean(x * x for x in w)
            upper_mean, upper_var = rate + extra, var + extra_var
            lower = stats.gamma.ppf(0.025, rate**2 / var, scale=var / rate)
            upper = stats.gamma.isf(0.025, upper_mean**2 / upper_var, scale=upper_var / upper_mean)
            error = max(abs(result.lower / lower - 1), abs(result.upper / upper - 1))
            if not (error <= 1e-10 and isclose(result.estimate, rate, rel_tol=1e-12)):
                raise ArithmeticError(f"Gamma mismatch for {state} {method}")
            print(
                f"{state} {method} per 1000   {rate:.6f} [{result.lower:.6f}, {result.upper:.6f}]   max relative difference vs SciPy {error:.3g}"
            )


if __name__ == "__main__":
    check_plants()
    check_rates()
