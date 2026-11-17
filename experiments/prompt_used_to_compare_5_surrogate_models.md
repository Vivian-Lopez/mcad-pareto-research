Extend the existing MC+AD runtime surrogate experiment to compare five models:

1. Linear through origin: \(T(M)=bM\)
2. Affine linear: \(T(M)=a+bM\)
3. Power law: \(T(M)=aM^b\)
4. Piecewise linear: \(T(M)=a+bM+d(M-k)_+\)
5. Gaussian Process regression with uncertainty estimates.

Use the same existing local-volatility workload, fixed configuration, target path count \(M^*\), and lower-path-count measurements from the dissertation.

Requirements:
- Keep the implementation in one readable Python file.
- Fit models using only measurements at \(M<M^*\).
- Predict runtime at \(M^*\).
- Where available, also predict peak memory using the same framework.
- Derive monetary execution cost from predicted runtime and the configuration's hourly instance price; do not train a separate cost model.
- Compare predicted values against held-out full-scale measurements.
- Report relative prediction error for each model and metric.
- Plot model predictions against observed measurements.
- Avoid data leakage and do not tune models using target-scale measurements.
- Explain any model that cannot be fitted reliably with the available probe data.

Keep the implementation minimal. Do not implement Pareto selection or empirical-gap elimination yet.