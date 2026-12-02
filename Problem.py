#!/usr/bin/python
# -*- coding: utf-8 -*-
from typing import Tuple


from draw_graph import draw_graph
from Graph import Graph
from Solution import Solution
from scipy.sparse.csgraph import NegativeCycleError
from collections import deque
from copy import deepcopy
import numpy as np


def read_exps(text):
    bracket_num = 0  # bracket_num == 0 oznacza, że nie jesteśmy w strukturze innego wyrażenia
    exps = []
    exp = ""
    for char in text[1:-1]:  # Dla znaków wewnątrz nawiasu
        if bracket_num == 0 and char == ",":  # Jeżeli to przecinek poza nawiasem, to mamy nowe wyrażenie
            exps.append(exp)  # Dodaj poprzednie wyrażenie do listy wyrażeń
            exp = ""  # Zresetuj obecne wyrażenie
        else:
            exp += char  # W przeciwnym przypadku, dodaj znak do wyrażenia
        if is_left_bracket(char):
            bracket_num += 1
        elif is_right_bracket(char):
            bracket_num -= 1
    exps.append(exp)
    return exps


def is_left_bracket(char):
    return char == "{" or char == "(" or char == "["


def is_right_bracket(char):
    return char == "}" or char == ")" or char == "]"


class Problem:
    def __init__(self):
        self.op_count = 0  # ilość operacji
        self.fixed_edges = []  # krawędzie konjunktywne
        self.alternative_edges = []  # krawędzie dysjunktywne

        self.job = []  # lista gdzie indeks to numer operacji, a wartość to zadanie
        self.job_ops = {}  # słownik list z operacjami w i-tym zadaniu

        self.machine = []  # lista gdzie indeks to numer operacji, a wartość to maszyna
        self.machine_ops = {}  # słownik list z operacjami, wykonywanymi na i-tej maszynie

        self.time = []  # lista gdzie indeks to numer operacji, a wartość to czas wykonania

        self.no_wait_chain_num = 0  # ilość łańcuchów no-wait
        self.no_wait_chain = []  # lista gdzie indeks to numer operacji, a wartość to numer bloku no-wait
        self.no_wait_ops = {0: []}  # słownik list z operacjami w i-tym bloku no-wait

        self.original_sol = None

        self.best_sol = None
        self.best_fitness = np.inf

    def add_new_op(self, time, machine, job, strict_order):
        self.time.append(time)
        self.machine.append(machine)
        self.job.append(job)
        if machine not in self.machine_ops:  # Jeżeli nie ma jeszcze tej maszyny
            self.machine_ops[machine] = []  # Stwórz nową listę dla tej maszyny
        self.machine_ops[machine].append(self.op_count)  # Dodaj do istniejącej listy dla maszyny
        if job not in self.job_ops:
            self.job_ops[job] = []
        self.job_ops[job].append(self.op_count)  # Dodaj do istniejącej listy dla zadania
        if strict_order:  # Jeżeli jesteśmy wewnątrz ścisłego porządku sekwencyjnego
            self.no_wait_chain.append(self.no_wait_chain_num)
            if self.no_wait_chain_num not in self.no_wait_ops:  # Jeżeli nie ma jeszcze tego bloku no-wait
                self.no_wait_ops[self.no_wait_chain_num] = []  # Stwórz nową listę dla tego łańcucha
            self.no_wait_ops[self.no_wait_chain_num].append(
                self.op_count)  # Dodaj do istniejącej listy dla łańcucha
        else:
            self.no_wait_chain.append(0)
            self.no_wait_ops[0].append(self.op_count)
        self.op_count += 1

    def add_fixed_edges(self, parse_res_all):
        for i in range(len(parse_res_all) - 1):  # Dodaj krawędzie last[i] -> first[i+1]
            for last_op_i in parse_res_all[i]["last"]:
                for first_op_i_plus_1 in parse_res_all[i + 1]["first"]:
                    self.fixed_edges.append((last_op_i, first_op_i_plus_1))

    def add_alternatives(self, parse_res_all):
        for i in range(len(parse_res_all)):  # Stwórz krawędzie dysjunktywne
            for j in range(i + 1, len(parse_res_all)):
                ops_i = parse_res_all[i]["ops"]
                ops_j = parse_res_all[j]["ops"]
                for op_i in ops_i:
                    for op_j in ops_j:
                        if isinstance(op_i, Tuple):
                            first_ops_i = op_i[0]
                            last_ops_i = op_i[1]
                        else:
                            first_ops_i = [op_i]
                            last_ops_i = [op_i]
                        if isinstance(op_j, Tuple):
                            first_ops_j = op_j[0]
                            last_ops_j = op_j[1]
                        else:
                            first_ops_j = [op_j]
                            last_ops_j = [op_j]
                        list_a = [(x, y) for x in last_ops_i for y in first_ops_j]
                        list_b = [(x, y) for x in last_ops_j for y in first_ops_i]
                        self.alternative_edges.append((list_a, list_b))

    def read_problem(self, problem_file):  # Funkcja czytająca problem z pliku txt
        first = []
        last = []
        self.add_new_op(0.0, 0, 0, False)
        with open(problem_file, "r") as file:
            job_num = 1
            for line in file:  # dla każdej linijki = dla każdego zadania
                line = line.strip()
                parse_res = self.parse(line, job_num)
                first.extend(parse_res["first"])
                last.extend(parse_res["last"])
                job_num += 1
        self.add_new_op(0.0, 0, 0, False)
        self.op_count -= 2
        edges_from_start = [{"first": [], "last": [0], "ops": []}, {"first": first, "last": [], "ops": []}]
        self.add_fixed_edges(edges_from_start)
        edges_to_end = [{"first": [], "last": last, "ops": []}, {"first": [self.op_count + 1], "last": [], "ops": []}]
        self.add_fixed_edges(edges_to_end)

        for same_machine_ops in self.machine_ops.values():
            for i in range(len(same_machine_ops)):
                for j in range(i + 1, len(same_machine_ops)):
                    op_i = same_machine_ops[i]
                    op_j = same_machine_ops[j]
                    if self.job[op_i] != self.job[op_j]:
                        self.alternative_edges.append(([(op_i, op_j)],
                                                       [(op_j, op_i)]))

        self.original_sol = Solution(self.op_count, len(self.alternative_edges), self.no_wait_chain_num,
                                     self.no_wait_ops, self.fixed_edges, self.time)

    def parse(self, text, job, strict_order=False):  # Rekurencyjna funkcja parsująca
        text = text.strip()
        first = []
        last = []
        ops = []
        if not is_left_bracket(text[0]):  # Jeżeli to operacja
            first.append(self.op_count)
            last.append(self.op_count)
            ops.append(self.op_count)
            time, machine = text.split(":")
            time, machine = float(time), int(machine)
            self.add_new_op(time, machine, job, strict_order)
        else:  # Jeżeli to nawias
            exps = read_exps(text)  # Czytanie wyrażeń wewnątrz nawiasu
            if not strict_order and text[0] == "[":  # Dodanie nowego łańcucha no-wait
                strict_order = True
                self.no_wait_chain_num += 1
            parse_res_all = [self.parse(x, job, strict_order) for x in exps]  # Rekurencja
            # Jeżeli porządek dowolny
            if text[0] == "{":
                self.add_alternatives(parse_res_all)
                for parse_res in parse_res_all:  # Zsumuj wszystkie first i last wyrażeń wewn.
                    first.extend(parse_res["first"])
                    last.extend(parse_res["last"])
            # Jeżeli porządek sekwencyjny (ścisły lub nie)
            if text[0] == "(" or text[0] == "[":
                self.add_fixed_edges(parse_res_all)
                # Zwróć first[0] i last[n]
                first = parse_res_all[0]["first"]
                last = parse_res_all[len(parse_res_all) - 1]["last"]
            if text[0] == "[":  # Gdy porządek ścisły
                ops.append((first, last))  # Dodaj tylko pierwsze i ostatnie operacje do tworzenia alternatyw
            else:  # Gdy zwykły porządek
                for parse_res in parse_res_all:  # Dodaj wszystkie operacje do tworzenia alternatyw
                    ops.extend(parse_res["ops"])
        return {"first": first, "last": last, "ops": ops}

    def print_problem(self):
        print("Ilość operacji:")
        print(self.op_count)
        print("Krawędzie stałe:")
        print(self.fixed_edges)
        print("Krawędzie alternatywne:")
        print(self.alternative_edges)
        print("Zadania:")
        print(self.job)
        print("Maszyny:")
        print(self.machine)
        print("Czasy wykonania:")
        print(self.time)
        print("Słownik zadań:")
        print(self.job_ops)
        print("Słownik maszyn:")
        print(self.machine_ops)
        print("Numery łańcuchów")
        print(self.no_wait_chain)
        print("Słownik łańcuchów")
        print(self.no_wait_ops)

    def draw_graph(self, original=False, show_time_numbers=False):
        hierarchy = {}
        for w in range(1, self.op_count + 1):
            job_num = self.job[w]
            nw_chain_num = self.no_wait_chain[w]

            if job_num not in hierarchy:
                hierarchy[job_num] = {}
            if nw_chain_num not in hierarchy[job_num]:
                hierarchy[job_num][nw_chain_num] = []
            hierarchy[job_num][nw_chain_num].append(w)

        graph_c_edges = self.fixed_edges.copy()
        graph_d_edges = []
        graph_back_edges = []
        if original:
            for list_a, list_b in self.alternative_edges:
                graph_d_edges.extend(list_a + list_b)
            for i in range(1, self.no_wait_chain_num + 1):
                graph_back_edges.extend(self.original_sol.back_edges[i])
        else:
            for i in range(len(self.best_sol.binary_list)):
                list_a, list_b = self.alternative_edges[i]
                if self.best_sol.binary_list[i] == 0:
                    graph_c_edges.extend(list_a)
                elif self.best_sol.binary_list[i] == 1:
                    graph_c_edges.extend(list_b)
                else:
                    graph_d_edges.extend(list_a + list_b)
            for i in range(1, self.no_wait_chain_num + 1):
                graph_back_edges.extend(self.best_sol.back_edges[i])

        draw_graph(self.op_count, graph_c_edges, graph_d_edges, graph_back_edges, hierarchy, self.machine, self.time,
                   show_time_numbers)

    def get_neighbours(self, curr_sol):
        return list(range(len(curr_sol.binary_list)))

    def tabu_search(self, max_iter, tabu_tenure, iter_no_improv_max):
        fitness_history = []
        best_fitness_history = []
        curr_sol = deepcopy(self.original_sol)
        curr_sol.construct_first_sol(self.alternative_edges, self.no_wait_chain, self.no_wait_ops, self.time)
        # print(curr_sol.binary_list)
        self.best_sol = curr_sol
        self.best_fitness = curr_sol.fitness()
        tabu_list = deque(maxlen=tabu_tenure)
        iter_num = 0
        iter_no_improv = 0
        while iter_num < max_iter and iter_no_improv < iter_no_improv_max:
            neighbours = self.get_neighbours(curr_sol)
            best_n = None
            best_n_fitness = np.inf
            no_improv = True
            for n in neighbours:
                change = curr_sol.make_move(n, self.alternative_edges, self.time, self.no_wait_chain, self.no_wait_ops)
                fitness = curr_sol.fitness()
                if fitness < self.best_fitness:
                    self.best_sol = curr_sol
                    self.best_fitness = fitness
                    best_n = n
                    best_n_fitness = fitness
                    no_improv = False
                    iter_no_improv = 0
                if fitness < best_n_fitness and n not in tabu_list:
                    best_n = n
                    best_n_fitness = fitness
                curr_sol.reverse_move(n, *change, self.time)
                # print(fitness, self.best_fitness)
            curr_sol.make_move(best_n, self.alternative_edges, self.time, self.no_wait_chain, self.no_wait_ops)
            tabu_list.append(best_n)
            if len(tabu_list) > tabu_tenure:
                tabu_list.popleft()
            iter_no_improv += int(no_improv)
            fitness_history.append(best_n_fitness)
            best_fitness_history.append(self.best_fitness)
        return fitness_history, best_fitness_history





