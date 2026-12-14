# Observed radial velocities

These files are unmodified from [RadVel commit 47a3e2d](https://github.com/California-Planet-Search/radvel/tree/47a3e2d684608f7c572316e2c3876338f19372b4/example_data). The [upstream MIT license](LICENSE) is included. [Tests](../../tests/test_velocity.py) check both file digests.

* [K2-24 data](https://github.com/California-Planet-Search/radvel/blob/47a3e2d684608f7c572316e2c3876338f19372b4/example_data/epic203771098.csv) contain 32 measurements. We use the columns t, vel and errvel from the [RadVel example](https://radvel.readthedocs.io/en/latest/tutorials/K2-24_Fitting%2BMCMC.html). See [Petigura and colleagues](https://arxiv.org/abs/1511.04497).
* [K2-131 data](https://github.com/California-Planet-Search/radvel/blob/47a3e2d684608f7c572316e2c3876338f19372b4/example_data/k2-131.txt) contain 39 HARPS-N and 31 PFS observations. We use time, mnvel and errvel, grouped by tel. See [Dai and colleagues](https://publications.lib.chalmers.se/records/fulltext/253325/local_253325.pdf).

The [loader](../velocities.py) uses all rows. Times are in days. Velocities and quoted uncertainties are in metres per second. The visit grouping and scatter test are benchmark choices, separate from the orbital analyses in the papers.

Only groups with repeated readings contribute scatter. For the visit calculation, 12 of 32 HIRES readings, 38 of 39 HARPS-N readings and all 31 PFS readings contribute. The [CSV](../results/velocity.csv) reports these counts separately. A visit can span several hours, so velocity can change during it. A constant mean is a testable assumption even within a visit.

We deliberately retain the unweighted scatter in physical units. A different statistic, summing squared residuals divided by their error variances after fitting the mean with inverse variance weights, has a single χ² distribution under the same Gaussian model. That simpler calculation needs no weighted sum solver.
