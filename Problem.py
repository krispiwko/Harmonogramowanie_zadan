#!/usr/bin/python
# -*- coding: utf-8 -*-
from typing import Tuple

from draw_graph import draw_graph
from Graph import Graph
from scipy.sparse.csgraph import NegativeCycleError
from collections import deque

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


def get_order_sizes(order_num):
    order_sizes = [0] * (max(order_num.values()) + 1)
    for node in order_num.keys():
        order_sizes[order_num[node]] += 1
    return order_sizes


def get_ordered_pairs(order_num, order_sizes):
    node_pairs = []
    single_nodes = {order: node for (node, order) in order_num.items() if order_sizes[order] == 1}
    for i in range(len(order_sizes) - 1):
        if order_sizes[i] == 1 and order_sizes[i + 1] == 1:
            node_pairs.append((single_nodes[i], single_nodes[i + 1]))
    return node_pairs


class Problem:
    def __init__(self):
        self.op_count = 0  # ilość operacji
        self.c_edges = []  # krawędzie konjunktywne
        self.d_edges = []  # krawędzie dysjunktywne

        self.job = []  # lista gdzie indeks to numer operacji, a wartość to zadanie
        self.job_ops = {}  # słownik list z operacjami w i-tym zadaniu

        self.machine = []  # lista gdzie indeks to numer operacji, a wartość to maszyna
        self.machine_ops = {}  # słownik list z operacjami, wykonywanymi na i-tej maszynie

        self.time = []  # lista gdzie indeks to numer operacji, a wartość to czas wykonania

        self.no_wait_chain_num = 0
        self.no_wait_chain = []  # lista gdzie indeks to numer operacji, a wartość to numer bloku no-wait
        self.no_wait_ops = {0: []}  # słownik list z operacjami w i-tym bloku no-wait
        self.no_wait_ordered_pairs = {}
        self.original_no_wait_ordered_pairs = {}

        self.curr_sol = []
        self.best_sol = []
        self.next_ops = [[]]
        self.prev_ops = [[]]

        self.graph_matrix = None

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
        self.add_c_edges(edges_from_start)
        edges_to_end = [{"first": [], "last": last, "ops": []}, {"first": [self.op_count + 1], "last": [], "ops": []}]
        self.add_c_edges(edges_to_end)

        for same_machine_ops in self.machine_ops.values():
            for i in range(len(same_machine_ops)):
                for j in range(i + 1, len(same_machine_ops)):
                    op_i = same_machine_ops[i]
                    op_j = same_machine_ops[j]
                    if self.job[op_i] != self.job[op_j]:
                        self.d_edges.append(([(op_i, op_j)],
                                             [(op_j, op_i)]))

        self.solution = [-1] * len(self.d_edges)
        self.sol_edges = self.c_edges.copy()

        for no_wait_chain in range(1, self.no_wait_chain_num + 1):
            self.no_wait_ordered_pairs[no_wait_chain] = self.get_new_ordered_pairs(no_wait_chain)
        self.original_no_wait_ordered_pairs = self.no_wait_ordered_pairs.copy()

        self.initialize_graph_matrix()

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
                self.add_c_edges(parse_res_all)
                # Zwróć first[0] i last[n]
                first = parse_res_all[0]["first"]
                last = parse_res_all[len(parse_res_all) - 1]["last"]
            if text[0] == "[":  # Gdy porządek ścisły
                ops.append((first, last))  # Dodaj tylko pierwsze i ostatnie operacje do tworzenia alternatyw
            else:  # Gdy zwykły porządek
                for parse_res in parse_res_all:  # Dodaj wszystkie operacje do tworzenia alternatyw
                    ops.extend(parse_res["ops"])
        return {"first": first, "last": last, "ops": ops}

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
        self.next_ops.append([])
        self.prev_ops.append([])
        self.op_count += 1

    def add_c_edges(self, parse_res_all):
        for i in range(len(parse_res_all) - 1):  # Dodaj krawędzie last[i] -> first[i+1]
            for last_op_i in parse_res_all[i]["last"]:
                for first_op_i_plus_1 in parse_res_all[i + 1]["first"]:
                    self.c_edges.append((last_op_i, first_op_i_plus_1))
                    self.prev_ops[first_op_i_plus_1].append(last_op_i)
                    self.next_ops[last_op_i].append(first_op_i_plus_1)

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
                        self.d_edges.append((list_a, list_b))

    def print_problem(self):
        print("Ilość operacji:")
        print(self.op_count)
        print("Krawędzie konjunktywne:")
        print(self.c_edges)
        print("Krawędzie dysjunktywne:")
        print(self.d_edges)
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
        print("Następne wierzchołki")
        print(self.next_ops)
        print("Poprzednie wierzchołki")
        print(self.prev_ops)
        print("Macierz grafu")
        print(self.graph_matrix)

    def draw_graph(self, original=False, time_num=False):
        hierarchy = {}
        for w in range(1, self.op_count + 1):
            job_num = self.job[w]
            nw_chain_num = self.no_wait_chain[w]

            if job_num not in hierarchy:
                hierarchy[job_num] = {}
            if nw_chain_num not in hierarchy[job_num]:
                hierarchy[job_num][nw_chain_num] = []
            hierarchy[job_num][nw_chain_num].append(w)

        graph_c_edges = self.c_edges.copy()
        graph_d_edges = []
        graph_back_edges = []
        if original:
            for list_a, list_b in self.d_edges:
                graph_d_edges.extend(list_a + list_b)
            for i in range(1, self.no_wait_chain_num + 1):
                graph_back_edges.extend(self.original_no_wait_ordered_pairs[i])
        else:
            for i in range(len(self.solution)):
                list_a, list_b = self.d_edges[i]
                if self.solution[i] == 0:
                    graph_c_edges.extend(list_a)
                elif self.solution[i] == 1:
                    graph_c_edges.extend(list_b)
                else:
                    graph_d_edges.extend(list_a + list_b)
            for i in range(1, self.no_wait_chain_num + 1):
                graph_back_edges.extend(self.no_wait_ordered_pairs[i])

        draw_graph(self.op_count, graph_c_edges, graph_d_edges, graph_back_edges, hierarchy, self.machine, self.time,
                   time_num)

    def add_edge(self, edge, back=False):
        tail, head, value = self.get_edge_data(edge, back)
        self.graph_matrix.add_edge((tail, head), value)
        self.next_ops[tail].append(head)
        self.prev_ops[head].append(tail)

    def del_edge(self, edge, back=False):
        tail, head, value = self.get_edge_data(edge, back)
        self.graph_matrix.del_edge((tail, head))
        self.next_ops[tail].remove(head)
        self.prev_ops[head].remove(tail)

    def bellman_ford(self, graph_matrix):
        return graph_matrix.bellman_ford(0, self.op_count + 1)

    def make_move(self, move_index, graph_matrix):
        prev_choice = self.curr_sol[move_index]
        new_choice = int(not prev_choice)
        edges_to_delete = self.d_edges[move_index][prev_choice]
        edges_to_add = self.d_edges[move_index][new_choice]


    def initialize_graph_matrix(self):
        self.graph_matrix = Graph((self.op_count + 2, self.op_count + 2))
        for edge in self.c_edges:
            tail = edge[0]
            head = edge[1]
            value = self.time[tail]
            self.graph_matrix.add_edge((tail, head), value)
        for no_wait_num in range(1, self.no_wait_chain_num + 1):
            for edge in self.no_wait_ordered_pairs[no_wait_num]:
                tail = edge[1]
                head = edge[0]
                value = -self.time[head]
                self.graph_matrix.add_edge((tail, head), value)

    def change_sol(self, index, choice):
        prev_choice = self.solution[index]
        edges_to_delete = []
        if prev_choice != -1:
            edges_to_delete = self.d_edges[index][prev_choice]
        for edge in edges_to_delete:
            self.del_edge(edge)
        added = []
        edges_to_add = self.d_edges[index][choice]
        for edge in edges_to_add:
            try:
                added.append(edge)
                print(edge)
                max_dist = self.add_edge(edge)
                self.change_no_wait_chain(edge, added, edges_to_delete)
            except NegativeCycleError:
                for added_edge in added:
                    self.del_edge(added_edge)
                for deleted_edge in edges_to_delete:
                    max_dist = self.add_edge(deleted_edge)
                return False, max_dist
        self.solution[index] = choice
        return True, max_dist

    def go_to_neighbour(self, neighbour):
        prev_choice = self.solution[neighbour]
        return self.change_sol(neighbour, not prev_choice)

    def compute_nw_chain_order(self, no_wait_chain):
        nw_nodes = self.no_wait_ops[no_wait_chain]

        prev_num = {node: 0 for node in nw_nodes}

        for node in nw_nodes:
            for prev_node in self.prev_ops[node]:
                if prev_node in nw_nodes:
                    prev_num[node] += 1

        zero_prev_set = {node for node in nw_nodes if prev_num[node] == 0}
        order_num = {node: 0 for node in nw_nodes}

        while zero_prev_set:
            node = zero_prev_set.pop()
            for next_node in self.next_ops[node]:
                if next_node in nw_nodes:
                    if order_num[next_node] <= order_num[node]:
                        order_num[next_node] = order_num[node] + 1

                    prev_num[next_node] -= 1
                    if prev_num[next_node] == 0:
                        zero_prev_set.add(next_node)

        return order_num

    def get_new_ordered_pairs(self, no_wait_chain):
        new_order_num = self.compute_nw_chain_order(no_wait_chain)
        new_order_sizes = get_order_sizes(new_order_num)
        new_ordered_pairs = get_ordered_pairs(new_order_num, new_order_sizes)
        return new_ordered_pairs

    def compare_ordered_pairs(self, no_wait_chain, new_ordered_pairs):
        edges_to_delete = []
        checked = {pair: False for pair in new_ordered_pairs}
        old_ordered_pairs = self.no_wait_ordered_pairs[no_wait_chain]
        for pair in old_ordered_pairs:
            if pair not in new_ordered_pairs:
                edges_to_delete.append(pair)
            else:
                checked[pair] = True
        edges_to_add = [pair for pair in new_ordered_pairs if not checked[pair]]
        return edges_to_add, edges_to_delete

    def construct_first_sol(self):
        for i in range(len(self.d_edges)):
            alternative_pair = self.d_edges[i]
            added = []
            deleted = []
            try:
                list_a = alternative_pair[0]
                for edge in list_a:
                    added.append((edge, False))
                    self.add_edge(edge)
                    self.change_no_wait_chain(edge, added, deleted)
                self.solution[i] = 0
            except NegativeCycleError:
                while added:
                    edge, back = added.pop()
                    self.del_edge(edge, back)
                while deleted:
                    edge = deleted.pop()
                    self.add_edge(edge, back=True)
                list_b = alternative_pair[1]
                for edge in list_b:
                    self.add_edge(edge)
                    self.change_no_wait_chain(edge, added, deleted)
                self.solution[i] = 1

    def get_edge_data(self, edge, back):
        if back:
            tail = edge[1]
            head = edge[0]
            value = -self.time[head]
        else:
            tail = edge[0]
            head = edge[1]
            value = self.time[tail]
        return tail, head, value

    def change_no_wait_chain(self, edge, added, deleted):
        no_wait_num = self.no_wait_chain[edge[0]]
        if no_wait_num != 0 and self.no_wait_chain[edge[1]] == no_wait_num:
            new_ordered_pairs = self.get_new_ordered_pairs(no_wait_num)
            edges_to_add, edges_to_delete = self.compare_ordered_pairs(no_wait_num, new_ordered_pairs)
            for edge_del in edges_to_delete:
                deleted.append(edge_del)
                self.del_edge(edge_del, back=True)
            for edge_add in edges_to_add:
                added.append((edge_add, True))
                self.add_edge(edge_add, back=True)
            self.no_wait_ordered_pairs[no_wait_num] = new_ordered_pairs

    def get_neighbours(self):
        return list(range(len(self.solution)))

    def tabo_search(self, max_iter, tabu_tenure, iter_no_improv_max):
        curr_sol = (self.solution, self.graph_matrix)
        self.best_sol = curr_sol
        tabu_list = deque(maxlen=tabu_tenure)
        iter_num = 0
        iter_no_improv = 0
        while iter_num < max_iter and iter_no_improv < iter_no_improv_max:
            neighbours = self.get_neighbours()
            for neigh in neighbours:
                changed, fitness =
                if neigh in tabu_list:




