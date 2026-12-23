#!/usr/bin/python
# -*- coding: utf-8 -*-
from typing import Tuple

from draw_graph import draw_graph
from Solution import Solution
from collections import deque, defaultdict, Counter
from array import array
from copy import deepcopy
import numpy as np
import matplotlib
import time
import pickle
import random
from pathlib import Path
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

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


def transitive_reduction(edges):
    """Return the edges of a DAG that are not implied by a longer path."""
    succ = defaultdict(dict)  # u -> {v: original edge}
    indeg = defaultdict(int)
    nodes = set()
    for e in edges:
        u, v = e[0], e[1]
        if v not in succ[u]:
            succ[u][v] = e
            indeg[v] += 1
        nodes.update((u, v))

    # topological order (Kahn)
    queue = deque(n for n in nodes if indeg[n] == 0)
    order = []
    while queue:
        u = queue.popleft()
        order.append(u)
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if len(order) != len(nodes):
        raise ValueError("selected edges contain a cycle")

    # descendants of every node, built from the sinks upward
    desc = {}
    for u in reversed(order):
        d = set()
        for w in succ[u]:
            d.add(w)
            d |= desc[w]
        desc[u] = d

    # keep (u, v) only if v is not reachable through another successor of u
    reduced = []
    for u, targets in succ.items():
        covered = set()
        for w in targets:
            covered |= desc[w]
        reduced.extend(e for v, e in targets.items() if v not in covered)
    return reduced


def make_path_from_preds(preds, start, end):
    node = preds[end]
    path = []
    while preds[node] != start:
        path.append(node)
        node = preds[node]
    return path


class InitialSolutionNotFound(Exception):
    pass


def sol_distance(sol1, sol2):
    sol1_binary_list = sol1.binary_list
    sol2_binary_list = sol2.binary_list
    distance = 0
    index = 0
    neighbours = set()
    for x, y in zip(sol1_binary_list, sol2_binary_list):
        if x != y:
            distance += 1
            neighbours.add(index)
        index += 1
    return distance, neighbours


class Problem:
    def __init__(self):
        self.op_count = 0  # ilość operacji
        self.fixed_edges = []  # krawędzie konjunktywne
        self.alternative_edges = []  # krawędzie dysjunktywne
        self.alternative_of_edge = {}

        self.job = []  # lista gdzie indeks to numer operacji, a wartość to zadanie
        self.job_ops = {}  # słownik list z operacjami w i-tym zadaniu

        self.machine = []  # lista gdzie indeks to numer operacji, a wartość to maszyna
        self.machine_ops = {}  # słownik list z operacjami, wykonywanymi na i-tej maszynie

        self.time = []  # lista gdzie indeks to numer operacji, a wartość to czas wykonania

        self.no_wait_chain_num = 0  # ilość łańcuchów no-wait
        self.no_wait_chain = []  # lista gdzie indeks to numer operacji, a wartość to numer bloku no-wait
        self.no_wait_ops = {0: []}  # słownik list z operacjami w i-tym bloku no-wait

        self.original_sol = None  # graf bez wybranych alternatyw (już istnieje)
        self.first_sol = None  # rozwiązanie z algorytmu konstrukcyjnego
        self.best_sol = None  # najlepsze rozwiązanie z i-TSAB (już istnieje)
        self.tabu_runs = []  # historia każdego wywołania tabu_search

        self.best_fitness = np.inf
        self.lower_bound = 0

        self.maxV = 0.5
        self.events = []  # chronologiczny log i-TSAB
        self.last_nis = None  # info o ostatnim wywołaniu new_initial_solution
        self._t0 = 0.0

    def _log(self, kind, **data):
        self.events.append({"t": time.time() - self._t0, "kind": kind, **data})

    def save(self, path):
        """Zapis całej instancji (problem + first_sol + best_sol + tabu_runs)."""
        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)  # atomowo: przerwany zapis nie uszkodzi starego pliku

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    def add_new_op(self, op_time, machine, job, strict_order):
        self.time.append(op_time)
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
        alternative_index = len(self.alternative_edges)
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
                        for edge in list_a + list_b:
                            self.alternative_of_edge[edge] = alternative_index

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

        # self.lower_bound = self.calculate_lower_bound()

    def parse(self, text, job, strict_order=False):  # Rekurencyjna funkcja parsująca
        text = text.strip()
        first = []
        last = []
        ops = []
        if not is_left_bracket(text[0]):  # Jeżeli to operacja
            first.append(self.op_count)
            last.append(self.op_count)
            ops.append(self.op_count)
            op_time, machine = text.split(":")
            op_time, machine = float(op_time), int(machine)
            self.add_new_op(op_time, machine, job, strict_order)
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

    def draw_graph(self, path, original=False, show_time_numbers=False, show_alternatives=False):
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
                if show_alternatives:
                    graph_d_edges.extend(list_a + list_b)
            for i in range(1, self.no_wait_chain_num + 1):
                graph_back_edges.extend(self.original_sol.back_edges[i])
        else:
            selected = []
            for i in range(len(self.best_sol.binary_list)):
                list_a, list_b = self.alternative_edges[i]
                if self.best_sol.binary_list[i] == 0:
                    selected.extend(list_a)
                elif self.best_sol.binary_list[i] == 1:
                    selected.extend(list_b)
                else:
                    if show_alternatives:
                        graph_d_edges.extend(list_a + list_b)
            graph_c_edges.extend(transitive_reduction(selected))
            for i in range(1, self.no_wait_chain_num + 1):
                graph_back_edges.extend(self.best_sol.back_edges[i])

        draw_graph(path, self.op_count, graph_c_edges, graph_d_edges, graph_back_edges, hierarchy, self.machine,
                   self.time,
                   show_time_numbers)

    def plot_history(self, run_labels=None, show_best=True, show_jumps=True, log_y=False):
        """Połączony wykres wszystkich wywołań TSAB (lub wybranych etykiet)."""

        runs = [r for r in self.tabu_runs if run_labels is None or r["label"] in run_labels]
        if not runs:
            return
        fig, ax = plt.subplots(figsize=(12, 5))
        offset, global_best = 0, np.inf
        xs_all, best_all = [], []
        for k, r in enumerate(runs):
            y = np.frombuffer(r["makespans"], dtype=np.float64)
            x = np.arange(offset, offset + len(y))
            ax.plot(x, y, lw=0.8, color=f"C{k % 10}", label=r["label"])
            if show_jumps:
                for j in r["jumps"]:
                    ax.axvline(offset + j, color="grey", lw=0.4, ls=":")
            global_best = min(global_best, y.min())
            xs_all.append(x)
            best_all.append(np.minimum.accumulate(np.minimum(y, global_best)))
            ax.axvline(offset, color="black", lw=0.6)  # początek nowego TSAB
            offset += len(y)
        if show_best:
            ax.plot(np.concatenate(xs_all), np.concatenate(best_all),
                    color="black", lw=1.6, label="najlepszy dotąd")
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel("iteracja (kolejne wywołania TSAB)")
        ax.set_ylabel("Cmax")
        ax.legend(ncol=4, fontsize=7)
        plt.tight_layout()
        plt.show()

    def print_path_summary(self):
        print(
            f"{'run':10} {'start':>8} {'best':>8} {'iters':>7} {'end':>10}  jumps (stall/cycle/no_move)  aspir oldest infeas")
        for r in self.tabu_runs:
            c = Counter(r["jump_causes"])
            print(f"{r['label']:10} {r['start_fitness']:8.1f} {r['best']:8.1f} {r['iterations']:7d} "
                  f"{r['end_reason']:>10}  {c['stall']:3d}/{c['cycle']:3d}/{c['no_move']:3d}"
                  f"{'':16}{r['aspirated']:5d} {r['oldest_tabu']:6d} {r['infeasible']:6d}")
        ulc = [e for e in self.events if e["kind"] == "ulc"]
        nis = Counter(e["nis"]["reason"] for e in self.events if e.get("nis"))
        print("ULC detections:", len(ulc), " NIS endings:", dict(nis))
        print("end:", next((e["reason"] for e in reversed(self.events) if e["kind"] == "end"), "?"))

    def plot_elite_path(self):
        import matplotlib.pyplot as plt
        rounds = [e for e in self.events if e["kind"] == "round"]
        ulc = [e["n"] for e in self.events if e["kind"] == "ulc"]
        fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
        n = [e["n"] for e in rounds]
        a1.plot(n, [e["star"] for e in rounds], "k", lw=2, label="C*")
        a1.plot(n, [min(e["fits"]) for e in rounds], label="najlepszy elitarny")
        a1.plot(n, [max(e["fits"]) for e in rounds], label="najgorszy elitarny")
        a2.plot(n, [max(e["dists"]) for e in rounds], label="max D(πk, πi)")
        a2.axhline(self.max_d, color="r", ls="--", label="maxD")  # zapisz max_d w self
        for x in ulc:
            a1.axvline(x, color="orange", lw=1); a2.axvline(x, color="orange", lw=1)
        a1.set_ylabel("Cmax"); a2.set_ylabel("odległość"); a2.set_xlabel("runda i-TSAB")
        a1.legend(); a2.legend(); plt.tight_layout(); plt.show()

    def construct_first_sol(self, algorithm):
        first_sol = deepcopy(self.original_sol)
        for i in range(len(self.alternative_edges)):
            left_alternatives = {i: self.alternative_edges[i] for i in range(len(self.alternative_edges)) if
                                 first_sol.binary_list[i] == -1}
            max_dist_matrix = first_sol.get_max_distance_matrix()
            best_move, best_choice = first_sol.get_best_move_and_choice(algorithm, left_alternatives,
                                                                        max_dist_matrix, self.time)
            added, deleted, deleted_back, nw_alteration = first_sol.make_move(best_move, self.alternative_edges,
                                                                              self.time, self.no_wait_chain,
                                                                              self.no_wait_ops, best_choice)
            if not first_sol.is_valid():
                first_sol.reverse_move(best_move, added, deleted, deleted_back, nw_alteration, self.time)
                first_sol.make_move(best_move, self.alternative_edges, self.time,
                                    self.no_wait_chain, self.no_wait_ops, int(not best_choice))
                if not first_sol.is_valid():
                    return None
        return first_sol

    def find_first_solution(self):
        for algorithm in ["AMCC1", "AMCC2", "SMCP", "SMBP", "SMSP"]:
            sol = self.construct_first_sol(algorithm)
            if sol is not None:
                self.first_sol = sol
                return sol
        raise InitialSolutionNotFound("Nie znaleziono rozwiązania początkowego!")

    def calculate_lower_bound(self):
        job_num = max(self.job)
        max_job_length = max((sum((self.time[op] for op in self.job_ops[job])) for job in range(1, job_num)))
        machine_num = max(self.machine)
        max_machine_length = max(
            (sum((self.time[op] for op in self.machine_ops[machine])) for machine in range(1, machine_num)))
        return max(max_job_length, max_machine_length)

    # @staticmethod
    # def get_neighbours(curr_sol):
    #     return list(range(len(curr_sol.binary_list)))
    #
    def get_neighbours(self, in_path):
        edges = set()
        for i in range(len(in_path) - 1):
            curr_node = in_path[i]
            next_node = in_path[i + 1]
            # Reverse order check: make_path_from_preds returns the path from end to start
            edge = (next_node, curr_node)
            if edge in self.alternative_of_edge:
                edges.add(edge)
        return [self.alternative_of_edge[edge] for edge in edges]

        # print(critical_path)
        # print([self.machine[critical_path[i]] for i in range(len(critical_path))])
        # print([self.job[critical_path[i]] for i in range(len(critical_path))])
        # critical_path = deepcopy(in_path)
        # curr_node = critical_path.pop()
        # next_node = critical_path.pop()
        # new_machine_block = True
        # new_job_block = True
        # edges = set()
        # if self.machine[curr_node] == self.machine[next_node]:
        #     new_machine_block = False
        # elif self.job[curr_node] == self.job[next_node]:
        #     new_job_block = False
        # while critical_path:
        #     prev_node, curr_node, next_node = curr_node, next_node, critical_path.pop()
        #     if new_machine_block and self.machine[curr_node] == self.machine[next_node]:
        #         new_machine_block = False
        #         new_job_block = True
        #         edges.add((prev_node, curr_node))
        #         edges.add((curr_node, next_node))
        #     elif new_job_block and self.job[curr_node] == self.job[next_node]:
        #         new_job_block = False
        #         new_machine_block = True
        #         edges.add((prev_node, curr_node))
        #         edges.add((curr_node, next_node))
        # return [self.alternative_of_edge[edge] for edge in edges if edge in self.alternative_of_edge]

    def new_initial_solution(self, sol0, sol1):
        new_sol = deepcopy(sol0)
        start_d, toward = sol_distance(sol0, sol1)
        toward = set(toward)  # arcs that still differ from sol1
        all_arcs = set(range(len(new_sol.binary_list)))
        flipped = set()  # arcs moved toward sol1; never undo
        max_iter = max(1, int(self.maxV * start_d))
        steps = away_moves = 0
        reason = "max_iter"

        for _ in range(max_iter):
            best_n, best_f, away = None, np.inf, False
            record = False
            for away in (False, True):
                candidates = (all_arcs - toward - flipped) if away else toward
                for n in candidates:
                    change = new_sol.make_move(n, self.alternative_edges, self.time,
                                               self.no_wait_chain, self.no_wait_ops)
                    fitness, _preds = new_sol.fitness()
                    if fitness < self.best_fitness:  # new record during relinking
                        self.best_fitness = fitness
                        record = True
                        break  # move n stays applied
                    new_sol.reverse_move(n, *change, self.time)
                    if fitness < best_f:
                        best_f, best_n = fitness, n
                if record or best_n is not None:  # away pass only if toward failed
                    break

            if record:
                reason = "new_best"
                break
            if best_n is None:  # no feasible move at all
                reason = "stuck"
                break

            new_sol.make_move(best_n, self.alternative_edges, self.time,
                              self.no_wait_chain, self.no_wait_ops)
            steps += 1
            if away:
                away_moves += 1
                toward.add(best_n)
            else:
                toward.remove(best_n)
                flipped.add(best_n)

        self.last_nis = {"reason": reason, "steps": steps, "planned": max_iter,
                         "away": away_moves, "dist": start_d, "remaining": len(toward)}
        return new_sol

    def _evaluate_neighbours(self, sol, neighbours):
        """Wykonalni sąsiedzi jako pary (fitness, n)."""
        res = []  # Wynik to lista
        for n in neighbours:  # Dla każdego sąsiada
            change = sol.make_move(n, self.alternative_edges, self.time,
                                   self.no_wait_chain, self.no_wait_ops)  # Wykonaj ruch
            f, _ = sol.fitness()  # Oblicz fitness
            sol.reverse_move(n, *change, self.time)  # Zrób ruch z powrotem
            if f < np.inf:  # Jeżeli sąsiad wykonalny
                res.append((f, n))  # Dodaj do wyniku
        res.sort(key=lambda t: t[0])  # Posortuj sąsiadów rosnąco względem fitness
        return res

    @staticmethod
    def _is_cycling(history, max_c, max_delta):
        h = history  # Historia fitness
        last = h[-1]
        for d in range(2, min(max_delta, len(h) // max_c) + 1):  # Dla różnych rozmiarów bloków z historii
            if h[len(h) - 1 - d] != last:  # Jeżeli nie zgadza się pierwszy fitness w bloku
                continue  # Idź dalej (nie sprawdzaj niepotrzebnie wszystkich bloków)
            block = h[-d:]  # Blok z d ostatnich dodanych fitness
            if all(h[len(h) - (k + 1) * d: len(h) - k * d] == block  # Jeżeli blok powtarza się max_c razy
                   for k in range(1, max_c)):
                return True  # Występuje cykl
        return False  # W przeciwnym razie, nie ma cyklu

    def _perturb(self, sol, n_moves=10, use_critical_only=False):
        """Apply up to n_moves random feasible alternative flips to escape a basin."""
        applied_moves = []
        all_indices = list(range(len(sol.binary_list)))

        for _ in range(n_moves * 5):  # limited attempts in case many moves are infeasible
            if len(applied_moves) >= n_moves:
                break

            if use_critical_only:
                f, preds = sol.fitness()
                if f == np.inf:
                    break
                cp = make_path_from_preds(preds, 0, self.op_count + 1)
                pool = self.get_neighbours(cp)
                if not pool:
                    pool = all_indices
            else:
                pool = all_indices

            n = random.choice(pool)
            change = sol.make_move(
                n, self.alternative_edges, self.time, self.no_wait_chain, self.no_wait_ops
            )
            f, _ = sol.fitness()
            if f < np.inf:
                applied_moves.append(n)
            else:
                sol.reverse_move(n, *change, self.time)

        return applied_moves

    #  Wewnętrzny tabu_search
    def tabu_search(self, start_sol, max_iter, label, tabu_tenure=8,
                    iter_no_improv_max=40000, iter_no_improv_bjt=7000,
                    max_promising=5, max_c=2, max_delta=100,
                    perturbs_left=5, perturb_strength=5):
        curr_sol = deepcopy(start_sol)  # Kopiujemy wprowadzone rozwiązanie
        curr_fit, preds = curr_sol.fitness()  # Obliczamy funkcję celu i poprzedniki z rozwiązania
        best_sol, best_fit = deepcopy(curr_sol), curr_fit  # Przypisujemy najlepsze rozwiązanie i najlepszą funkcję celu
        critical_path = make_path_from_preds(preds, 0, self.op_count + 1)  # Obliczamy ścieżkę krytyczną
        run = {"label": label or f"run-{len(self.tabu_runs)}",
               "start_fitness": curr_fit,
               "makespans": array("d", [curr_fit]),
               "jumps": [], "jump_causes": [],
               "aspirated": 0, "oldest_tabu": 0, "infeasible": 0,
               "end_reason": "max_iter", "best": best_fit, "iterations": 0}
        self.tabu_runs.append(run)

        tabu = deque(maxlen=tabu_tenure)  # Lista Tabu to kolejka dwustronna
        promising = []  # back-jump stack, max_promising entries
        history = []  # Historia fitness do wykrywania cykli, resetuje się przy znalezieniu lepszego rozw.
        limit = iter_no_improv_max  # Limit iteracji
        iter_no_improv = 0  # Iteracje bez zmian
        need_jump = False  # Flaga do perturbacji
        iter_num = 0  # Liczba wszystkich iteracji

        while iter_num < max_iter:  # Dopóki liczba iteracji nie przekroczy max_iter
            iter_num += 1  # Zwiększ licznik iteracji
            pre = None  # Zresetuj pre

            if need_jump:
                cause, need_jump = need_jump, False
                if promising:
                    run["jumps"].append(len(run["makespans"]))
                    run["jump_causes"].append(cause)
                    entry = promising[-1]
                    move_f, move_n = entry["moves"].pop(0)
                    if not entry["moves"]:
                        promising.pop()
                    curr_sol = deepcopy(entry["sol"])
                    tabu = deque(entry["tabu"], maxlen=tabu_tenure)
                    limit, iter_no_improv = iter_no_improv_bjt, 0
                    history.clear()
                elif perturbs_left > 0:
                    perturbs_left -= 1
                    applied_moves = self._perturb(curr_sol, n_moves=perturb_strength)
                    if not applied_moves:
                        run["end_reason"] = "exhausted"
                        break
                    tabu.clear()
                    for m in applied_moves:
                        tabu.append(m)
                    run["jumps"].append(len(run["makespans"]))
                    run["jump_causes"].append(f"perturb_{cause}")
                    curr_fit, preds = curr_sol.fitness()
                    critical_path = make_path_from_preds(preds, 0, self.op_count + 1)
                    history.clear()
                    iter_no_improv = 0
                    continue  # skip the normal move step below for this iteration
                else:
                    run["end_reason"] = "exhausted"
                    break
            else:
                neighbours = self.get_neighbours(critical_path)
                cands = self._evaluate_neighbours(curr_sol, neighbours)
                run["infeasible"] += len(neighbours) - len(cands)  # NOWE
                chosen = None
                for f, n in cands:
                    if n not in tabu or f < best_fit:
                        chosen = (f, n)
                        if n in tabu:
                            run["aspirated"] += 1  # NOWE
                        break
                if chosen is None and cands:
                    chosen = min(cands, key=lambda c: tabu.index(c[1]))
                    run["oldest_tabu"] += 1  # NOWE
                if chosen is None:
                    need_jump = "no_move"  # NOWE (było True)
                    continue

                move_f, move_n = chosen  # move_f = fitness, move_n = ruch do sąsiada
                if move_f < best_fit:  # Jeżeli fitness lepszy od najlepszego w tym Tabu Search
                    pre = (deepcopy(curr_sol), list(tabu),  # Dodaj do listy do możliwego backtrackingu
                           [c for c in cands if
                            c[1] != move_n])  # (rozw., lista_tabu, inni sąsiedzi (uporządkowani rosnąco))
                run["makespans"].append(curr_fit)  # NOWE: koniec iteracji,
                # po bloku if/else z najlepszym
            # TO SIĘ WYKONUJE NAWET PO PERTURBACJI!
            curr_sol.make_move(move_n, self.alternative_edges, self.time,
                               self.no_wait_chain, self.no_wait_ops)  # Wykonaj najlepszy ruch
            curr_fit, preds = curr_sol.fitness()  # Oblicz fitness
            critical_path = make_path_from_preds(preds, 0, self.op_count + 1)  # Policz ścieżkę krytyczną
            tabu.append(move_n)  # Dodaj ruch do listy Tabu (lista Tabu sama kasuje zbyt stare ruchy!)

            if curr_fit < best_fit:  # Jeżeli obecne rozwiązanie najlepsze
                best_sol, best_fit = deepcopy(curr_sol), curr_fit  # Zaktualizuj najlepsze rozw.
                self.best_fitness = min(self.best_fitness, best_fit)  # Zaktualizuj najlepszy fitness
                limit, iter_no_improv = iter_no_improv_max, 0  # Zresetuj iteracje bez poprawy
                history.clear()  # Wyczyść historię fitness
                if pre is not None and pre[
                    2]:  # Jeżeli pre zostało stworzone w wyniku ruchu, a nie perturbacji i ma sąsiadów
                    promising.append({"sol": pre[0], "tabu": pre[1], "moves": pre[2]})  # Dodaj do promising
                    if len(promising) > max_promising:  # Jeżeli za dużo promising
                        promising.pop(0)  # Wywal najstarszego promising
            else:  # Jeżeli nie ma poprawy
                iter_no_improv += 1  # Zwiększ licznik
                history.append(curr_fit)  # Dodaj do historii fitness
                if len(history) > 2 * max_delta * max_c:  # Jeżeli historia za długa
                    del history[:-max_delta * max_c]  # Usuń najstarsze z historii
                if iter_no_improv >= limit:
                    need_jump = "stall"  # NOWE
                elif self._is_cycling(history, max_c, max_delta):
                    need_jump = "cycle"  # NOWE
        run["best"], run["iterations"] = best_fit, iter_num  # NOWE: przed return
        return best_sol, best_fit

    def i_tsab(self, start_sol, max_e=8, max_d=5, time_limit=None,
               ts_max_iter=10 ** 9, **ts_kwargs):
        self._t0 = time.time()  # jedyny zegar: logi i limit czasu
        out_of_time = lambda: time_limit is not None and time.time() - self._t0 > time_limit
        self.max_d = max_d  # potrzebne w plot_elite_path
        self.events, self.tabu_runs, self.last_nis = [], [], None  # nowy przebieg = nowe logi

        # ---- rozwiązanie początkowe (z algorytmu konstrukcyjnego) ----
        self.first_sol = deepcopy(start_sol)
        first_fit = self.first_sol.fitness()[0]
        self.best_fitness = first_fit  # C*: bez starych wartości z poprzedniego uruchomienia
        self._log("start", fitness=first_fit, max_e=max_e, max_d=max_d, maxV=self.maxV)

        star_sol, star_fit = None, np.inf

        def finish(reason):
            """Jedno wyjście: zapis najlepszego i wpis 'end' na każdej ścieżce."""
            self.best_sol, self.best_fitness = star_sol, star_fit
            self._log("end", reason=reason, star=star_fit, rounds=round_no)
            return star_sol, star_fit

        round_no = 0

        # ---- faza inicjalizacji: budowa zbioru elitarnego ES ----
        pi0 = deepcopy(start_sol)
        sol, fit = self.tabu_search(pi0, ts_max_iter, label="init-1", **ts_kwargs)
        elite = [(sol, fit)]
        star_sol, star_fit = deepcopy(sol), fit
        self._log("init", idx=1, nis=None, phi_fit=first_fit, fitness=fit,
                  run=len(self.tabu_runs) - 1)

        for idx in range(2, max_e + 1):
            if out_of_time():
                return finish("time")
            phi = self.new_initial_solution(elite[-1][0], pi0)  # między π^{i-1} a π^0
            nis = self.last_nis  # zapamiętaj przed tabu_search
            phi_fit = phi.fitness()[0]
            sol, fit = self.tabu_search(phi, ts_max_iter, label=f"init-{idx}", **ts_kwargs)
            elite.append((sol, fit))
            if fit < star_fit:
                star_sol, star_fit = deepcopy(sol), fit
            self._log("init", idx=idx, nis=nis, phi_fit=phi_fit, fitness=fit,
                      run=len(self.tabu_runs) - 1)

        # ---- faza pracy: zawężanie ES do centrum ----
        seen_states = set()  # detektor ULC
        end_reason = "time"  # jeśli pętla skończy się przez czas
        while not out_of_time():
            round_no += 1
            k = min(range(len(elite)), key=lambda i: elite[i][1])  # centrum = najlepszy elitarny
            centre = elite[k][0]
            dists = [sol_distance(centre, e[0])[0] for e in elite]
            l = max(range(len(elite)), key=lambda i: dists[i])  # najdalszy od centrum
            self._log("round", n=round_no, k=k, l=l, fits=[e[1] for e in elite],
                      dists=dists, star=star_fit)  # przed testem stopu

            if dists[l] < max_d:
                end_reason = "converged"
                break

            signature = (k, l, tuple(e[1] for e in elite))
            if signature in seen_states:  # ULC
                self._log("ulc", n=round_no, k=k, l=l, fits=[e[1] for e in elite])
                elite[l] = (deepcopy(centre), elite[k][1])  # π^k w miejsce π^l
                seen_states.clear()
                continue
            seen_states.add(signature)

            phi = self.new_initial_solution(centre, elite[l][0])  # między π^k a π^l
            nis = self.last_nis
            phi_fit = phi.fitness()[0]
            old_fit = elite[l][1]
            sol, fit = self.tabu_search(phi, ts_max_iter, label=f"work-{round_no}", **ts_kwargs)
            elite[l] = (sol, fit)  # bezwarunkowa zamiana

            improved = fit < star_fit
            if improved:
                star_sol, star_fit = deepcopy(sol), fit
            self._log("replace", n=round_no, l=l, old=old_fit, new=fit, phi_fit=phi_fit,
                      nis=nis, run=len(self.tabu_runs) - 1, improved_star=improved)

        return finish(end_reason)


"""    def tabu_search(self, curr_sol, max_iter, tabu_tenure, iter_no_improv_max):
        # print(curr_sol.binary_list)
        self.best_sol = curr_sol
        self.best_fitness, preds = curr_sol.fitness()
        critical_path = make_path_from_preds(preds, 0, self.op_count + 1)
        tabu_list = deque(maxlen=tabu_tenure)
        iter_num = 0
        iter_no_improv = 0
        while iter_num < max_iter and iter_no_improv < iter_no_improv_max:
            iter_num += 1
            neighbours = self.get_neighbours(critical_path)
            if not neighbours:
                break
            best_n = None
            best_n_fitness = np.inf
            best_n_preds = None
            no_improv = True
            for n in neighbours:
                change = curr_sol.make_move(n, self.alternative_edges, self.time, self.no_wait_chain, self.no_wait_ops)
                fitness, preds = curr_sol.fitness()
                if fitness < self.best_fitness:
                    self.best_sol = curr_sol
                    self.best_fitness = fitness
                    best_n = n
                    best_n_fitness = fitness
                    best_n_preds = preds
                    no_improv = False
                    iter_no_improv = -1
                elif fitness < best_n_fitness and n not in tabu_list:
                    best_n = n
                    best_n_fitness = fitness
                    best_n_preds = preds
                curr_sol.reverse_move(n, *change, self.time)
                # print(fitness, self.best_fitness)
            iter_no_improv += int(no_improv)
            if best_n is None:
                tabu_list.popleft()
                continue
            curr_sol.make_move(best_n, self.alternative_edges, self.time, self.no_wait_chain, self.no_wait_ops)
            critical_path = make_path_from_preds(best_n_preds, 0, self.op_count + 1)
            print(best_n, best_n_fitness)
            tabu_list.append(best_n)
            if len(tabu_list) > tabu_tenure:
                tabu_list.popleft()
        return curr_sol"""
