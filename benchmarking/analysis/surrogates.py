"""Small, fixed-setting extrapolators. No target-dependent model selection."""
import numpy as np

MODELS = ('Origin', 'Affine', 'Power law', 'Piecewise', 'GP')
MIN_POINTS = dict(zip(MODELS, (2, 3, 3, 4, 3)))


def fit_model(name, paths, values):
    """Return predict(paths) -> (mean, latent SD or None).

    Require at least one residual degree of freedom for parametric fits;
    three distinct probes for the fixed GP. Power law fits log responses.
    GP settings match the historical comparison: RBF length=max(paths),
    signal SD=probe SD, noise SD=0.1 signal SD; no optimisation.
    """
    x, y = np.asarray(paths, float), np.asarray(values, float)
    if name not in MODELS:
        raise ValueError('unknown model')
    if len(x) != len(y) or len(np.unique(x)) != len(x):
        raise ValueError('need one value per distinct path count')
    if len(x) < MIN_POINTS[name]:
        raise ValueError(f'insufficient probes: {len(x)} < {MIN_POINTS[name]}')
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.any(x <= 0) or np.any(y <= 0):
        raise ValueError('need finite positive paths and observations')
    scale = x.max()
    x = x / scale
    if name == 'Power law':
        coef = np.linalg.lstsq(np.c_[np.ones(len(x)), np.log(x)], np.log(y), rcond=None)[0]
        return lambda m: (np.exp(coef[0] + coef[1]*np.log(np.asarray(m)/scale)), None)
    if name == 'GP':
        center = y.mean()
        spread = y.std() or max(abs(center)*0.1, 1e-12)
        kernel = lambda a, b: np.exp(-0.5*(a[:, None]-b[None, :])**2)
        chol = np.linalg.cholesky(kernel(x, x) + (0.01+1e-10)*np.eye(len(x)))
        weights = np.linalg.solve(chol.T, np.linalg.solve(chol, (y-center)/spread))
        def predict(m):
            cross = kernel(np.asarray(m, float)/scale, x)
            projected = np.linalg.solve(chol, cross.T)
            return (center + spread*(cross@weights),
                    spread*np.sqrt(np.maximum(1-(projected**2).sum(axis=0), 0)))
        return predict
    knot = np.median(x)
    def design(z):
        if name == 'Origin':
            return z[:, None]
        if name == 'Affine':
            return np.c_[np.ones(len(z)), z]
        return np.c_[np.ones(len(z)), z, np.maximum(z-knot, 0)]
    matrix = design(x)
    coef, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=None)
    if rank != matrix.shape[1]:
        raise ValueError('rank deficient design')
    return lambda m: (design(np.asarray(m, float)/scale)@coef, None)


def pareto_indices(values):
    """All minimised: <= in every coordinate, < in at least one; retain ties."""
    a = np.asarray(values, float)
    if a.ndim != 2 or not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise ValueError('Pareto objectives must be finite and positive')
    return {i for i, v in enumerate(a)
            if not np.any(np.all(a <= v, axis=1) & np.any(a < v, axis=1))}
