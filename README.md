# drift-detection

Compare a reference batch against a new batch of data and flag the features that moved.
PSI for numeric and categorical features, two-sample KS for numeric, chi-square for categorical.

```
pip install -r requirements.txt
python demo.py
python -m pytest -q      # 7 passed in 0.39s
```

## Rules of thumb used

| PSI | verdict |
| --- | --- |
| < 0.10 | stable |
| 0.10 - 0.25 | moderate |
| > 0.25 | major |

PSI bins are quantiles of the reference batch (10 by default), with the outer edges widened to
+/- infinity so unseen values in the new batch still land in a bin instead of being dropped.

## Real output (`python demo.py`)

```
feature       kind              PSI    p_value   KS/chi2  verdict
age           numeric        0.0084   2.96e-02     0.038  stable
order_value   numeric        0.1944   2.24e-39     0.177  moderate
sessions_7d   numeric        0.0085   4.04e-01     0.024  stable
device        categorical    0.1922   1.01e-60   276.281  moderate
plan          categorical    0.0007   6.10e-01     0.989  stable

needs investigation: ['order_value', 'device']
any major drift: False
```

Two things worth noticing:

- `order_value` and `device` are the features that moved (PSI 0.19 each). The demo deliberately
  shifted both: order value up and wider, and an Android surge at the expense of iOS.
- `age` has a KS p-value of 0.03, i.e. "significant" at 95%, while its PSI is 0.008, i.e. stable.
  Both are correct: with 5000 reference and 2000 current rows, a 0.5-year mean shift is detectable
  but tiny. This is why the verdict comes from effect size (PSI) and the p-value is reported
  alongside it, not instead of it.

## API

`drift_report(reference, current)` takes two dicts of `feature -> 1-D values` and returns
`FeatureDrift` objects. Single-feature helpers: `check_numeric`, `check_categorical`,
`psi_numeric`, `psi_categorical`. `any_major(report)` is a one-line gate for a pipeline.

## Limits

- PSI on quantile bins needs a reference batch of at least a few hundred rows for the bins to be
  stable; small references produce noisy PSI.
- Numeric only through PSI/KS: no multivariate drift (no reconstruction error, no domain
  classifier), so correlated shifts that keep each marginal intact are missed.
- Chi-square assumes each row is an independent observation of one category, which holds for
  user-level features but not for nested or repeated observations.
- Nothing here stores history; wire it into your batch job and persist the PSI values yourself.

## Files

| file | purpose |
| --- | --- |
| `drift.py` | PSI, KS, chi-square, report |
| `demo.py` | 5 features, 2 of them shifted, printed above |
| `tests/test_drift.py` | same-distribution near zero, shifted distribution flagged, edge cases |
