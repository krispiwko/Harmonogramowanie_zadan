from Problem import Problem
import matplotlib.pyplot as plt

problem = Problem()
problem.read_problem("instancje_test/benchmark_10x10.txt")
# problem.print_problem()
start_sol = problem.find_first_solution()
problem.save("zapisy/first_sol")
# #%%
# problem = Problem.load("zapisy/first_sol")
# ts_kwargs = {"tabu_tenure": 8,
#              "iter_no_improv_max": 10000,
#              "iter_no_improv_bjt": 2000,
#              "max_promising": 3,
#              "max_c": 2,
#              "max_delta": 20}
# star_sol, star_fit = problem.i_tsab(start_sol, max_e=8, max_d=3, time_limit=300,
#                                     ts_max_iter=10 ** 6, **ts_kwargs)
# problem.plot_history()
# problem.plot_elite_path()
#%%
from Problem import Problem
problem = Problem.load("zapisy/first_sol")
ts_kwargs = {"tabu_tenure": 15,
             "iter_no_improv_max": 10000,
             "iter_no_improv_bjt": 2000,
             "max_promising": 5,
             "max_c": 3,
             "max_delta": 30,
             "perturbs_left": 5,
             "perturb_strength": 10}
start_sol = problem.first_sol
star_sol, star_fit = problem.i_tsab(start_sol, max_e=8, max_d=4, time_limit=300,
                                    ts_max_iter=10 ** 6, **ts_kwargs)
problem.print_path_summary()
problem.save("zapisy/wynik")

  #%%

problem = Problem.load("zapisy/wynik")
problem.plot_history()


