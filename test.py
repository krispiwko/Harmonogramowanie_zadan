import importlib
import Solution as S
import Problem as P

# Reload in case you run inside IPython / Jupyter
importlib.reload(S)
importlib.reload(P)

problem = P.Problem.load("zapisy/first_sol")

best_sol, best_fit = problem.oscillation_tabu_search(
    problem.first_sol,
    max_iter=50000,
    time_limit=60,
    tabu_tenure=15,
    lam_init=1.0,
    lam_min=0.05,
    lam_max=1000.0,
    lam_inc=1.02,
    lam_dec=0.98,
    update_interval=5,
    sample_size=15,
    max_evals=30,
    osc_patience=50,
    dive_steps=4,
    max_repair_steps=6,
    label="osc-ts",
)

run = problem.tabu_runs[0]
print(f"Best feasible Cmax: {best_fit}")
print(f"Iterations: {run['iterations']}, Dives: {run['dives']}, Restarts: {run['restarts']}, end: {run['end_reason']}")
print(f"Feasible steps: {run['feasible_steps']}, Infeasible steps: {run['infeasible_steps']}")
print(f"Repaired moves: {run['repaired_moves']}, Skipped cycles: {run['infeasible']}")
print(f"Min lam: {min(run['lambdas']):.4f}, Max lam: {max(run['lambdas']):.4f}")
print(f"Unique Cmax values: {sorted(set(run['makespans']))}")
print(f"Best_matches: {run['best_matches']}")

problem.save("zapisy/wynik_osc")
problem.plot_history()