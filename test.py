from Problem import Problem
from Problem import get_order_sizes
from Problem import get_ordered_pairs

problem = Problem()
problem.read_problem("problem.txt")
# problem.print_problem()

problem.construct_first_sol()
print(problem.change_sol(10, 1))
print(problem.change_sol(22, 1))
print(problem.change_sol(15, 1))
print(problem.change_sol(12, 1))
print(problem.change_sol(12, 1))
print(problem.change_sol(11, 1))

problem.draw_graph(original=False)