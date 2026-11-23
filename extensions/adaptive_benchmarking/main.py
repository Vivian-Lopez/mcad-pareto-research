from __future__ import annotations

from enum import Enum, auto
from collections import deque
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from benchmarking.profiling.guarded_sha.reporting import read_observations
from benchmarking.profiling.guarded_sha.config import ObjectiveWeights

CAMPAIGN = (ROOT / "results/guarded_sha_local_vol_gcp/20260611_152107"
            / "combined_clean/20260611_153812")
BALANCED = ObjectiveWeights("balanced", 0.5, 0.5)


class Action(Enum):
    RUN_CONFIGURATION = auto()
    CHOOSE_CONFIGURATION = auto()

class Configuration:
    ...


class POMDP:
    def __init__(self, S, A, T, O, Z, R, d, b):
        self.S = S
        self.A = A
        self.T = T
        self.O = O
        self.Z = Z
        self.R = R
        self.d = d
        self.b = b

class POMDPSolver:
    def __init__(self, problem_specification: POMDP):
        self.problem_specification = problem_specification

    def run(self) -> Result:
        return Result(None, None)

class Result:
    def __init__(self, runtime_regret: float | None, cost_regret: float | None):
        self.runtime_regret = runtime_regret
        self.cost_regret = cost_regret

def runtime_cost_hypervolume(pareto_frontier: list[tuple[float, float]]) -> float:
    ...

def specific_discount_factor() -> float:
    ...

def local_vol_case():
    """Offline fixture for the report's balanced AD-required deployment choice."""
    pool = [
        row for row in read_observations([CAMPAIGN / "candidate_observations.csv"])
        if row.task == "ad_required"
    ]
    candidate_ids = sorted({row.candidate_id for row in pool})
    problem = POMDP(
        S={candidate: None for candidate in candidate_ids},
        A=set(Action),
        T=None,
        O=deque(),
        Z=None,
        R=BALANCED,
        d=None,
        b={candidate: None for candidate in candidate_ids},
    )
    return problem, pool


if __name__ == "__main__":
    problem, pool = local_vol_case()
    print(f"European local volatility | AD required | {problem.R.name}")
    print(f"{len(problem.S)} candidates, {len(pool)} archived measurements, "
          f"{len(problem.O)} observations acquired")
    print("Path budgets", sorted({row.budget_M for row in pool}))
    result = POMDPSolver(problem).run()
    print("Dummy solver | runtime regret", result.runtime_regret,
          "| cost regret", result.cost_regret)

    with (CAMPAIGN / "recommendations.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["task"] == "ad_required" and row["objective"] == problem.R.name:
                print(f"{row['method']} | {row['candidate_id']} | "
                      f"score {float(row['objective_score']):.6f} | "
                      f"objective regret {row['objective_regret_pct']}%")
