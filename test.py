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
    time_limit=300,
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

run = problem.tabu_runs[0]
hd = run["hamming_dists"]
ht = run["hamming_total_dists"]
n_alts = len(problem.alternative_edges)

print(f"Best feasible Cmax: {best_fit}")
print(f"Iterations: {run['iterations']}, Dives: {run['dives']}, Method 3 repairs: {run['method3_repairs']}")
if hd:
    print(f"Hamming (repair only): min={min(hd)}, avg={sum(hd)/len(hd):.1f}, max={max(hd)} / {n_alts}")
    print(f"Hamming (dive+repair): min={min(ht)}, avg={sum(ht)/len(ht):.1f}, max={max(ht)} / {n_alts}")
from collections import Counter

logs = run["repair_logs"]
cmax_counts = Counter(round(x["cmax_after"], 6) for x in logs)
ht = sorted(x["hamming_total"] for x in logs)
hd = sorted(x["hamming"] for x in logs)

print("Top post-repair Cmax:", cmax_counts.most_common(5))
print(f"hamming(repair)  median={hd[len(hd)//2]}, p90={hd[int(0.9*len(hd))]}")
print(f"hamming(d+r)     median={ht[len(ht)//2]}, p90={ht[int(0.9*len(ht))]}")
print("Net-zero repairs (dive+repair == 0):", sum(d == 0 for d in ht))
print("Small repairs (dive+repair <= 3):   ", sum(d <= 3 for d in ht))
print("Big repairs (repair >= 30):         ", sum(d >= 30 for d in hd))
problem.save("zapisy/wynik_osc")
problem.plot_history()