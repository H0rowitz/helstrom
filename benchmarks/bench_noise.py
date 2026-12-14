"""Check the Gamma plus Gaussian solver by conditioning on the Gaussian."""

import math

from scipy.integrate import quad
from scipy.special import gammaincc

from helstrom import GammaSum


def reference(shape: float, sigma: float, x: float) -> float:
    def integrand(z: float) -> float:
        gamma_tail = gammaincc(shape, max(0.0, x - sigma * z))
        return float(gamma_tail) * math.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)

    # The omitted normal mass outside 22 standard deviations is below 3e-107.
    p, err = quad(integrand, -22, 22, points=[0], epsabs=1e-95, epsrel=5e-14)
    if not (p > 1e-80 and err < 1e-11 * p):
        raise ArithmeticError(f"Unresolved reference for {(shape, sigma, x)}")
    return p


def main():
    threshold = 1e-10
    total = failures = 0
    worst = 0.0
    print("Gamma shape    sigma       x       reference        helstrom        rel error")
    for shape, sigma in [
        (0.0001, 0.0025),
        (0.0001, 0.005),
        (0.001, 0.008),
        (0.01, 0.025),
        (0.05, 0.06),
        (0.5, 1 / 6),
        (1, 0.3),
    ]:
        dist = GammaSum([1.0], [shape], sigma=sigma)
        for x in [1, 5, 10, 20, 25, 30, 50, 100, 150]:
            ref = reference(shape, sigma, x)
            value = dist.sf(x)
            rel = abs(value / ref - 1)
            total += 1
            worst = max(worst, rel)
            if not rel <= threshold:
                failures += 1
            print(f"{shape:9g} {sigma:11.5g} {x:7g} {ref:16.9e} {value:16.9e} {rel:13.3g}")
    print(f"Checked {total} cases. Worst relative error {worst:.4g}. Failures {failures}.")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
