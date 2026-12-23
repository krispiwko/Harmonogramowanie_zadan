#!/usr/bin/python
# -*- coding: utf-8 -*-

from Problem import Problem

graph = Problem()
graph.read_problem("rys4.txt")
graph.draw_graph("przed", original=True, show_alternatives=True)
graph.best_sol = graph.find_first_solution()
graph.draw_graph("po", original=False)