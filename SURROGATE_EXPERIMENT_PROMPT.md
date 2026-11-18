# Research task: Evaluate surrogate reliability and strengthen experimental evidence

You have access to my MC+AD dissertation, research-extension codebase, existing surrogate experiments and benchmark results.

## Research objective

Investigate whether low-path-count measurements can reliably predict full-scale runtime and peak memory for MC+AD configurations, and whether the resulting predictions are sufficiently reliable for eventual budgeted Pareto set identification.

Use my existing mathematical formulation:

- \(\mathcal C\): finite set of configurations (engine, AD mode, cloud instance).
- \(M^*\): full-scale target path count.
- \(N\), model parameters and required outputs remain fixed.
- \(T_c(M)\): expected runtime.
- \(S_c(M)\): peak memory.
- \(p_c\): hourly cloud instance price.
- Full-scale objective vector:

\[
f(c)=\left(T_c(M^*),S_c(M^*),\frac{p_cT_c(M^*)}{3600}\right).
\]

All three objectives are minimised. Runtime and memory are predicted; monetary execution cost is derived from predicted runtime.

The longer-term problem is fixed-budget, multi-fidelity Pareto identification under noisy, heterogeneous evaluation costs. **Do not implement a new Pareto selection algorithm in this task.**

## 1. Audit the existing experiments

Before changing code, inspect the existing surrogate implementation, experimental results and benchmark datasets.

Determine:

- Which real workloads, configurations, cloud instances and path counts were tested.
- How many independent repetitions exist.
- Whether full-scale observations were held out correctly.
- Whether each surrogate has enough observations to be identifiable and meaningfully validated.
- Whether prediction errors and model rankings are stable.
- Whether the existing results support any general conclusions.

Clearly distinguish observations, supported conclusions and untested hypotheses.

## 2. Expand the experiments where necessary

Use the existing benchmarking infrastructure and data wherever possible.

Compare:

1. Linear through origin.
2. Affine linear.
3. Power law.
4. Piecewise linear.
5. Gaussian Process regression.

Prioritise broad coverage of existing, numerically valid configurations over excessive hyperparameter tuning.

Where practical:

- Evaluate multiple engines, AD modes and cloud instances.
- Use several lower-path-count observations.
- Test multiple held-out target path counts.
- Include repeated measurements to quantify noise.
- Include configurations exhibiting nonlinear scaling or runtime-ranking changes.
- Evaluate peak memory as well as runtime.
- Record the monetary and computational cost of collecting probe observations.

Do not invent measurements or extrapolate conclusions beyond the available evidence.

Use existing data first. If new cloud benchmarking would incur charges, estimate the cost and do not launch paid resources without approval.

## 3. Evaluate model reliability

For each model, report:

- Runtime and memory absolute/relative errors.
- Median, 90th-percentile and worst-case errors across held-out cases.
- Error distributions across configurations and target path counts.
- Model failure cases and whether they correspond to identifiable scaling regimes.
- Prediction uncertainty and empirical interval coverage, where supported.
- Total probe expenditure and approximate model-fitting overhead.

Avoid using held-out full-scale measurements for fitting, tuning or choosing hyperparameters.

Use configuration-level or workload-level held-out validation where appropriate to assess generalisation.

For models with insufficient training observations, report this explicitly rather than forcing a fit.

## 4. Assess relevance to configuration selection

Using existing full-scale benchmark measurements as ground truth, evaluate whether surrogate predictions:

- Correctly identify the fastest configuration.
- Preserve important runtime rankings.
- Recover the runtime–memory–cost Pareto frontier.
- Introduce false eliminations of genuinely Pareto-optimal configurations.

Report Pareto precision, recall and F1 where appropriate.

This is an **offline diagnostic**, not an implementation of adaptive empirical-gap elimination.

Be especially careful about numerical feasibility, near ties, measurement uncertainty and the definition of Pareto dominance.

## 5. Decide whether the evidence is convincing

Answer the following questions based on the results:

1. Are the experiments large and diverse enough to support conclusions?
2. Which surrogate models perform reliably, and under what conditions?
3. Do more complex models materially outperform simpler baselines?
4. Can low-fidelity measurements support reliable full-scale configuration selection?
5. Where does extrapolation fail?
6. Is the additional probing cost justified?
7. What evidence is still missing before investigating surrogate-assisted empirical-gap elimination?

Do not manufacture a positive conclusion. Negative results and failure cases are valuable.

## 6. Deliverables

Update the existing code with minimal, maintainable changes.

Produce:

- Reproducible experiments and evaluation scripts.
- Relevant plots and summary tables.
- A concise Markdown report, `SURROGATE_EXPERIMENT_RESULTS.md`, describing methodology, results, limitations and defensible conclusions.
- A Markdown file, `SURROGATE_EXPERIMENT_PROMPT.md`, containing this exact research prompt.
- Clear commands to reproduce the results.

Reuse existing conventions and avoid unnecessary dependencies or architectural changes.

## 7. Verification and Git

1. Run the relevant tests.
2. Execute the experiments.
3. Verify that reported results agree with generated outputs.
4. Inspect the Git diff and ensure no unrelated changes, secrets or large benchmark artefacts are included.
5. Commit the changes with a descriptive message, such as:

   `research: evaluate surrogate reliability across MC+AD configurations`

6. Push the commit to the current working branch's configured remote.

Do not force-push, overwrite unrelated changes or create a new branch unnecessarily. If pushing fails, report why.

Finally, summarise:

- Experiments completed.
- Key quantitative results.
- Whether the conclusions are supported.
- Remaining research limitations.
- Commit hash and push status.

## Research principles

Prioritise scientific validity over producing impressive metrics.

Keep the implementation understandable enough for me to defend in a technical interview.

Do not introduce methods or complexity that the available evidence cannot justify.

The intended outcome is a defensible empirical understanding of when low-f