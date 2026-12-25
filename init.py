import importlib
from pathlib import Path

import Solution as S
import Problem as P

# Reload in case you are running inside IPython / Jupyter
importlib.reload(S)
importlib.reload(P)

# --- Configuration ---
PROBLEM_FILE = "instancje_test/benchmark_20x20.txt"
SAVE_PATH = Path("zapisy/first_sol")
SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

# --- Initialize Problem & First Solution ---
problem = P.Problem()
problem.read_problem(PROBLEM_FILE)

first_sol = problem.find_first_solution(fast=True)
first_fit, _ = first_sol.fitness()

print(f"Operations:   {problem.op_count}")
print(f"Alternatives: {len(problem.alternative_edges)}")
print(f"No-wait chains: {problem.no_wait_chain_num}")
print(f"Initial feasible Cmax: {first_fit}")

lb_info = problem.compute_lower_bounds()
lb = lb_info["best_lb"]
print(f"Lower Bound Value: {lb}")

# Save for the main test script
problem.save(SAVE_PATH)
print(f"Saved initialized problem to: {SAVE_PATH}")