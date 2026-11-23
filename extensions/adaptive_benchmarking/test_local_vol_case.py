from extensions.adaptive_benchmarking.main import POMDPSolver, local_vol_case


def test_balanced_ad_local_vol_case_starts_before_first_probe():
    problem, pool = local_vol_case()
    candidates = {
        f"ad_required|european_local_vol|jax|{mode}|{family}-standard-4"
        for mode in ("forward", "reverse")
        for family in ("e2", "n2", "n2d", "c2d", "t2d")
    }
    expected = {
        (candidate, budget)
        for candidate in candidates
        for budget in (1_000, 5_000, 25_000, 100_000)
    }
    assert len(pool) == len(expected)
    assert {(row.candidate_id, row.budget_M) for row in pool} == expected
    assert set(problem.S) == set(problem.b) == candidates
    assert (problem.R.runtime_weight, problem.R.cost_weight) == (0.5, 0.5)
    assert len(problem.O) == 0
    result = POMDPSolver(problem).run()
    assert result.runtime_regret is None and result.cost_regret is None
