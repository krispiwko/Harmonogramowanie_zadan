from Problem import Problem
import matplotlib.pyplot as plt

problem = Problem()
problem.read_problem("problem.txt")
# problem.print_problem()

history = problem.tabu_search(max_iter=1000, tabu_tenure=5, iter_no_improv_max=100)
# print(problem.change_sol(10, 1))
# print(problem.change_sol(22, 1))
# print(problem.change_sol(15, 1))
# print(problem.change_sol(12, 1))
# print(problem.change_sol(12, 1))
# print(problem.change_sol(11, 1))

problem.draw_graph(original=False, show_time_numbers=True)
x = range(len(history[0]))
plt.plot(x, history[0], x, history[1])
plt.savefig("wykres.png", dpi=300, bbox_inches="tight")
plt.close()