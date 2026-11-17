# Task: Implement a minimal runtime surrogate for my MC+AD research extension

Create **one simple Python file** implementing a baseline surrogate that predicts the runtime and cloud execution cost of an existing Monte Carlo + Automatic Differentiation (MC+AD) configuration at a larger path count.

Use my existing dissertation, mathematical problem formulation and repository. This is the first experiment in a broader research extension, **not an implementation of the full optimisation algorithm**.

## 1. Mathematical problem formulation

**Problem: Fixed-budget, multi-fidelity Pareto set identification under noisy, heterogeneous evaluation costs.**

Let:

- \(\mathcal C=\{c_1,\ldots,c_K\}\) be a finite set of MC+AD runtime configurations. A configuration specifies choices such as numerical engine, AD mode and cloud instance.
- \(M^*\) be the target Monte Carlo path count. The time-step count \(N\), model parameters and required outputs remain fixed.
- \(T_c(M)\) be the unknown expected runtime, in seconds, of configuration \(c\) at path count \(M\).
- \(p_c\) be the hourly cloud instance price associated with configuration \(c\).
- \(B\) be the total monetary benchmarking budget.

The full-scale objective vector is

\[
f(c)=\left(T_c(M^*),\frac{p_cT_c(M^*)}{3600}\right).
\]

Both runtime and monetary cost are minimised.

Define Pareto dominance \(f(c')\prec f(c)\) to mean that \(c'\) is no worse than \(c\) in either objective and strictly better in at least one.

The true Pareto set is

\[
\mathcal P^*=
\left\{
c\in\mathcal C_{\mathrm{feasible}}:
\nexists c'\in\mathcal C_{\mathrm{feasible}}
\text{ such that }f(c')\prec f(c)
\right\}.
\]

Feasibility includes satisfying the workload's required outputs and numerical-correctness constraints.

### Sequential benchmarking formulation

An adaptive benchmarking policy \(\pi\) sequentially chooses actions

\[
a_t=(c_t,M_t,r_t),\qquad M_t\leq M^*,
\]

where \(r_t\) is the number of repetitions.

Each action produces noisy runtime observations and incurs evaluation cost \(e(a_t)\), potentially including cloud provisioning, compilation, warm-up and other relevant overheads.

The policy must satisfy

\[
\sum_{t=1}^{T_\pi}e(a_t)\leq B
\]

and returns an estimated Pareto set \(\widehat{\mathcal P}_B^\pi\).

One possible research objective is to minimise expected hypervolume regret:

\[
\min_\pi\;
\mathbb E\left[
HV(\mathcal P^*)-
HV(\widehat{\mathcal P}_B^\pi)
\right]
\]

subject to the benchmarking budget.

Use a common, fixed hypervolume reference point when comparing sets. The expression above is the intended research objective; do not implement or optimise it in this task.

## 2. Scope of this implementation

Implement **only the first building block**: a surrogate for \(T_c(M^*)\) for one fixed configuration \(c\).

Choose an actual **local-volatility Monte Carlo workload and one configuration** from a runtime–cost Pareto-frontier experiment in my dissertation's Experiments and Results section.

Reuse its exact:

- Local-volatility model and workload parameters.
- Time-step count \(N\) and required outputs.
- Numerical engine, AD mode (if applicable) and cloud instance.
- Existing benchmark measurements or benchmarking functions.
- Hourly instance price \(p_c\).

Identify the corresponding dissertation figure or experiment.

Do not create a synthetic workload or invent configuration details.

## 3. Baseline surrogate

Use a simple affine runtime model:

\[
\widehat T_c(M)=\alpha_c+\beta_cM.
\]

Fit \(\alpha_c,\beta_c\) using noisy runtime observations from smaller path counts \(M_i<M^*\).

Use the existing repetitions or timing aggregation methodology where available. Keep the fitting procedure simple, for example NumPy least squares.

Predict full-scale runtime:

\[
\widehat T_c(M^*)=\widehat\alpha_c+
\widehat\beta_cM^*.
\]

Then predict execution cost:

\[
\widehat C_c(M^*)=
\frac{p_c\widehat T_c(M^*)}{3600}.
\]

This cost is the predicted execution charge under the dissertation's continuous hourly-rate model. It is distinct from the total benchmarking expenditure \(e(a_t)\), which can include overheads.

## 4. Validation

If an actual measurement at \(M^*\) exists, use it **only for validation**, never for fitting.

Report:

- Predicted runtime and cost.
- Observed runtime and cost.
- Absolute and relative prediction errors.

If there are insufficient smaller-\(M\) measurements to fit the affine model, report this explicitly rather than inventing data.

## 5. Implementation requirements

- Create **one Python file only**.
- Reuse the existing repository wherever possible.
- Keep the code short, readable and mathematically transparent.
- Make the probe path counts and \(M^*\) easy to change.
- Avoid unnecessary abstractions, classes and dependencies.
- Do not modify the existing benchmarking framework.
- Do not implement multiple surrogate models, uncertainty estimation, Pareto-frontier recovery or empirical-gap elimination.
- Do not silently substitute a different workload or pricing model.

## 6. Expected output

Running the script should display:

1. Selected dissertation experiment, workload and configuration.
2. Probe path counts and measured runtimes.
3. Fitted \(\alpha_c,\beta_c\).
4. Target path count \(M^*\).
5. Predicted runtime \(\widehat T_c(M^*)\).
6. Predicted execution cost \(\widehat C_c(M^*)\).
7. Observed values and prediction errors, if available.

Before coding, briefly identify the exact dissertation experiment and repository data/functions you intend to reuse.

**Success criterion:** A minimal, reproducible baseline demonstrating whether low-fidelity measurements can predict the full-scale runtime and execution cost of one real MC+AD configuration.

This should provide the foundation for later extending the surrogate across configurations and integrating it with my existing empirical-gap elimination algorithm.