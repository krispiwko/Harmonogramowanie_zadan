#!/usr/bin/python
# -*- coding: utf-8 -*-
from typing import Tuple

from draw_graph import draw_graph
from Solution import Solution
from collections import deque, defaultdict, Counter
from array import array
from bisect import insort
from copy import deepcopy
import heapq
import numpy as np
import matplotlib
import time
import pickle
import random
from pathlib import Path
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

class ParserError(ValueError):
    """Base class for all input file parsing errors."""
    def __init__(self, message, line_num=None, snippet=None):
        location = f"Line {line_num}" if line_num is not None else "Input"
        detail = f" near '{snippet}'" if snippet else ""
        super().__init__(f"[{location}{detail}] {message}")
        self.line_num = line_num
        self.snippet = snippet

class EmptyLineError(ParserError):
    """Raised when an expression or sub-expression is empty."""

class UnmatchedBracketError(ParserError):
    """Raised when an opening or closing bracket has no matching pair, or types mismatch."""

class MissingCommaError(ParserError):
    """Raised when two adjacent expressions/operations are not separated by a comma."""

class EmptyExpressionError(ParserError):
    """Raised when there is a trailing/leading comma or double comma (', ,')."""

class MissingColonError(ParserError):
    """Raised when an operation is missing the ':' separator between time and machine."""

class InvalidOperationError(ParserError):
    """Raised when an operation's time or machine cannot be parsed as float/int or has extra colons."""

MATCHING_BRACKETS = {"(": ")", "[": "]", "{": "}"}
LEFT_BRACKETS = set(MATCHING_BRACKETS.keys())
RIGHT_BRACKETS = set(MATCHING_BRACKETS.values())

def is_left_bracket(ch):
    return ch in LEFT_BRACKETS

def read_exps(text, line_num=None):
    """
    Splits a bracketed expression into its top-level comma-separated sub-expressions.
    Assumes `text` has already had whitespace removed.
    """
    if not text or text[0] not in LEFT_BRACKETS:
        raise UnmatchedBracketError("Expected an opening bracket '(', '[', or '{'.", line_num, text)

    open_br = text[0]
    expected_close = MATCHING_BRACKETS[open_br]

    # Verify the outer bracket is properly closed at the very end using a stack
    stack = []
    exps = []
    current_start = 1

    for i, ch in enumerate(text):
        if ch in LEFT_BRACKETS:
            # Check for missing comma before an opening bracket (e.g. "5:1(2:3,4:5)" or "(1:2)(3:4)")
            if i > 1 and len(stack) == 1 and text[i - 1] not in (",", *LEFT_BRACKETS):
                raise MissingCommaError(
                    f"Missing ',' before '{ch}'.", line_num, text[max(0, i - 5):i + 5]
                )
            stack.append(ch)
        elif ch in RIGHT_BRACKETS:
            if not stack:
                raise UnmatchedBracketError(
                    f"Extra closing bracket '{ch}' with no matching opening bracket.",
                    line_num, text[max(0, i - 5):i + 5]
                )
            top = stack.pop()
            if MATCHING_BRACKETS[top] != ch:
                raise UnmatchedBracketError(
                    f"Mismatched brackets: '{top}' closed by '{ch}'.",
                    line_num, text[max(0, i - 5):i + 5]
                )
            # If we just closed the outer bracket before the end of the string -> missing comma or extra text
            if not stack and i != len(text) - 1:
                raise MissingCommaError(
                    f"Unexpected text '{text[i + 1:]}' after closing '{ch}' (missing outer brackets or comma?).",
                    line_num, text[i:i + 10]
                )
        elif ch == "," and len(stack) == 1:
            part = text[current_start:i]
            if not part:
                raise EmptyExpressionError(
                    "Empty expression before ',' (check for leading or double commas).",
                    line_num, text[max(0, i - 5):i + 5]
                )
            exps.append(part)
            current_start = i + 1
        else:
            # If we are right after a closing bracket at depth 1 and see a non-comma/non-bracket char
            if i > 0 and len(stack) == 1 and text[i - 1] in RIGHT_BRACKETS:
                raise MissingCommaError(
                    f"Missing ',' after '{text[i - 1]}'.", line_num, text[max(0, i - 5):i + 5]
                )

    if stack:
        unclosed = stack[-1]
        raise UnmatchedBracketError(
            f"Unclosed bracket '{unclosed}' (expected '{MATCHING_BRACKETS[unclosed]}').",
            line_num, text[-10:]
        )

    # Grab the final sub-expression before the closing outer bracket
    last_part = text[current_start:-1]
    if not last_part:
        if len(exps) == 0:
            raise EmptyExpressionError(
                f"Empty bracket expression '{open_br}{expected_close}'.", line_num, text
            )
        raise EmptyExpressionError(
            f"Trailing comma before '{expected_close}'.", line_num, text[-10:]
        )
    exps.append(last_part)

    return exps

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

        self.events = []  # chronologiczny log i-TSAB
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
            for line_num, line in enumerate(file, start=1):
                # Remove ALL whitespace (spaces, tabs, newlines) to make parser immune to spaces
                cleaned = "".join(line.split())
                if not cleaned:
                    continue  # Ignore completely blank lines in the txt file
                parse_res = self.parse(cleaned, job_num, strict_order=False, line_num=line_num)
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
                        alt_idx = len(self.alternative_edges)
                        self.alternative_edges.append(([(op_i, op_j)],
                                                       [(op_j, op_i)]))
                        self.alternative_of_edge[(op_i, op_j)] = alt_idx
                        self.alternative_of_edge[(op_j, op_i)] = alt_idx

        self.original_sol = Solution(self.op_count, len(self.alternative_edges), self.no_wait_chain_num,
                                     self.no_wait_ops, self.fixed_edges, self.time)
        lb_info = self.compute_lower_bounds()
        self.lower_bound = lb_info["best_lb"]

    def parse(self, text, job, strict_order=False, line_num=None):  # Rekurencyjna funkcja parsująca
        # Extra safety if parse() is called directly with spaces
        text = "".join(text.split())
        if not text:
            raise EmptyExpressionError("Expression is empty.", line_num, text)

        first = []
        last = []
        ops = []

        if not is_left_bracket(text[0]):  # Jeżeli to operacja
            if text[0] in RIGHT_BRACKETS:
                raise UnmatchedBracketError(
                    f"Unexpected closing bracket '{text[0]}' with no matching opening bracket.",
                    line_num, text
                )
            if ":" not in text:
                raise MissingColonError(
                    f"Operation '{text}' is missing ':' between duration and machine.",
                    line_num, text
                )
            parts = text.split(":")
            if len(parts) != 2:
                raise InvalidOperationError(
                    f"Operation '{text}' has too many ':' separators (expected 'time:machine').",
                    line_num, text
                )
            time_str, machine_str = parts
            if not time_str or not machine_str:
                raise InvalidOperationError(
                    f"Operation '{text}' is missing duration or machine number.",
                    line_num, text
                )
            try:
                op_time = float(time_str)
            except ValueError:
                raise InvalidOperationError(
                    f"Invalid operation duration '{time_str}' in '{text}'.",
                    line_num, text
                )
            try:
                machine = int(machine_str)
            except ValueError:
                raise InvalidOperationError(
                    f"Invalid machine number '{machine_str}' in '{text}'.",
                    line_num, text
                )

            first.append(self.op_count)
            last.append(self.op_count)
            ops.append(self.op_count)
            self.add_new_op(op_time, machine, job, strict_order)
        else:  # Jeżeli to nawias
            exps = read_exps(text, line_num=line_num)
            if not strict_order and text[0] == "[":  # Dodanie nowego łańcucha no-wait
                strict_order = True
                self.no_wait_chain_num += 1
            parse_res_all = [self.parse(x, job, strict_order, line_num=line_num) for x in exps]

            if text[0] == "{":  # Jeżeli porządek dowolny
                self.add_alternatives(parse_res_all)
                for parse_res in parse_res_all:
                    first.extend(parse_res["first"])
                    last.extend(parse_res["last"])
            if text[0] == "(" or text[0] == "[":  # Jeżeli porządek sekwencyjny (ścisły lub nie)
                self.add_fixed_edges(parse_res_all)
                first = parse_res_all[0]["first"]
                last = parse_res_all[-1]["last"]
            if text[0] == "[":  # Gdy porządek ścisły
                ops.append((first, last))
            else:  # Gdy zwykły porządek
                for parse_res in parse_res_all:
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

    def plot_history(
        self,
        run_labels=None,
        show_best=True,
        show_jumps=True,
        show_violations=True,
        show_scores=False,
        log_y=False,
    ):
        """Połączony wykres wszystkich wywołań TSAB / Oscillation TS (lub wybranych etykiet)."""

        runs = [r for r in self.tabu_runs if run_labels is None or r["label"] in run_labels]
        if not runs:
            return

        fig, ax = plt.subplots(figsize=(12, 5))
        ax_viol = ax.twinx() if show_violations else None

        offset, global_best = 0, np.inf
        xs_all, best_all = [], []

        for k, r in enumerate(runs):
            y = np.frombuffer(r["makespans"], dtype=np.float64)
            x = np.arange(offset, offset + len(y))
            ax.plot(x, y, lw=0.8, color=f"C{k % 10}", label=f"{r['label']} (Cmax)")

            if show_scores and "scores" in r:
                s = np.frombuffer(r["scores"], dtype=np.float64)
                ax.plot(x, s, lw=0.7, ls="-.", alpha=0.7, color=f"C{k % 10}",
                        label=f"{r['label']} (Score)")

            if show_violations and "violations" in r and ax_viol is not None:
                v = np.frombuffer(r["violations"], dtype=np.float64)
                ax_viol.plot(x, v, lw=0.8, ls="--", alpha=0.65, color="crimson",
                             label="Violation V" if k == 0 else None)

            if show_jumps:
                for j in r["jumps"]:
                    ax.axvline(offset + j, color="grey", lw=0.4, ls=":")

            # Track best strictly feasible Cmax if violation history exists
            if "violations" in r:
                v = np.frombuffer(r["violations"], dtype=np.float64)
                y_feas = np.where(v <= 1e-9, y, np.inf)
            else:
                y_feas = y

            run_best = np.minimum.accumulate(np.minimum(y_feas, global_best))
            global_best = run_best[-1]
            xs_all.append(x)
            best_all.append(run_best)

            ax.axvline(offset, color="black", lw=0.6)
            offset += len(y)

        if show_best:
            best_curve = np.concatenate(best_all)
            if np.any(np.isfinite(best_curve)):
                ax.plot(np.concatenate(xs_all), best_curve,
                        color="black", lw=1.6, label="best feasible Cmax")

        if log_y:
            ax.set_yscale("log")

        ax.set_xlabel("iteracja")
        ax.set_ylabel("Cmax")

        # Combine legends from both axes
        handles, labels = ax.get_legend_handles_labels()
        if ax_viol is not None:
            ax_viol.set_ylabel("No-wait violation (V)", color="crimson")
            ax_viol.tick_params(axis="y", labelcolor="crimson")
            h2, l2 = ax_viol.get_legend_handles_labels()
            handles += h2
            labels += l2

        ax.legend(handles, labels, ncol=3, fontsize=8, loc="upper right")
        plt.tight_layout()
        plt.show()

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

    def construct_first_sol_fast(self, rule="EST"):
        """
        Fast event-driven constructive heuristic (no Bellman-Ford).
        Available rules:
          - "EST":  Earliest feasible Start Time (tie-break: Most Work Remaining)
          - "ECT":  Earliest feasible Completion Time
          - "MWKR": Most Work Remaining in the job
          - "LBT":  Longest Block Time first (great for tight no-wait chains)
          - "JOB":  Original job-by-job file order
        """
        # 1. Pre-group each job's ops into blocks (single op or whole no-wait chain)
        job_blocks = {}
        rem_work = {}
        for job_id in sorted(self.job_ops.keys()):
            ops = self.job_ops[job_id]
            blocks = []
            i = 0
            while i < len(ops):
                op = ops[i]
                chain_id = self.no_wait_chain[op]
                if chain_id == 0:
                    blocks.append([op])
                    i += 1
                else:
                    block = []
                    while i < len(ops) and self.no_wait_chain[ops[i]] == chain_id:
                        block.append(ops[i])
                        i += 1
                    blocks.append(block)
            job_blocks[job_id] = blocks
            rem_work[job_id] = sum(self.time[op] for op in ops)

        start_times = [0.0] * (self.op_count + 2)
        machine_intervals = defaultdict(list)  # machine -> sorted list of (start, end)

        def find_leftmost_block_start(block_ops, earliest_start):
            offsets = []
            acc = 0.0
            for op in block_ops:
                offsets.append(acc)
                acc += self.time[op]

            t = earliest_start
            while True:
                conflict = False
                for op, off in zip(block_ops, offsets):
                    m = self.machine[op]
                    s_op = t + off
                    e_op = s_op + self.time[op]
                    for b_start, b_end in machine_intervals[m]:
                        if b_start >= e_op - 1e-12:
                            break
                        if b_end > s_op + 1e-12:
                            t = max(t, b_end - off)
                            conflict = True
                            break
                    if conflict:
                        break
                if not conflict:
                    return t, offsets, acc

        # Job-by-job pointer state
        block_ptr = {j: 0 for j in job_blocks}
        job_time = {j: 0.0 for j in job_blocks}
        active_jobs = set(job_blocks.keys())

        while active_jobs:
            best_key = None
            best_choice = None

            if rule == "JOB":
                chosen_job = min(active_jobs)
                b_ops = job_blocks[chosen_job][block_ptr[chosen_job]]
                t, offsets, dur = find_leftmost_block_start(b_ops, job_time[chosen_job])
                best_choice = (chosen_job, b_ops, t, offsets, dur)
            else:
                for j in active_jobs:
                    b_ops = job_blocks[j][block_ptr[j]]
                    t, offsets, dur = find_leftmost_block_start(b_ops, job_time[j])
                    comp = t + dur
                    rw = rem_work[j]

                    if rule == "EST":
                        key = (t, -rw, j)
                    elif rule == "ECT":
                        key = (comp, -rw, j)
                    elif rule == "MWKR":
                        key = (-rw, t, j)
                    elif rule == "LBT":
                        key = (-dur, t, -rw, j)
                    else:
                        raise ValueError(f"Unknown rule: {rule}")

                    if best_key is None or key < best_key:
                        best_key = key
                        best_choice = (j, b_ops, t, offsets, dur)

            j, b_ops, t, offsets, dur = best_choice
            for b_op, off in zip(b_ops, offsets):
                s_op = t + off
                e_op = s_op + self.time[b_op]
                start_times[b_op] = s_op
                insort(machine_intervals[self.machine[b_op]], (s_op, e_op))

            job_time[j] = t + dur
            rem_work[j] -= dur
            block_ptr[j] += 1
            if block_ptr[j] >= len(job_blocks[j]):
                active_jobs.remove(j)

        cmax = max(
            (start_times[op] + self.time[op] for op in range(1, self.op_count + 1)),
            default=0.0,
        )
        start_times[self.op_count + 1] = cmax

        # Encode back into alternative graph
        first_sol = deepcopy(self.original_sol)
        for alt_idx, (list_a, list_b) in enumerate(self.alternative_edges):
            u, v = list_a[0]
            choice = 0 if start_times[u] <= start_times[v] else 1
            first_sol.make_move(
                alt_idx,
                self.alternative_edges,
                self.time,
                self.no_wait_chain,
                self.no_wait_ops,
                new_choice=choice,
            )

        return first_sol, cmax

    def find_first_solution(self, fast=True, rules=("EST", "ECT", "MWKR", "LBT", "JOB")):
        if fast:
            best_sol = None
            best_cmax = np.inf
            best_rule = None

            for rule in rules:
                sol, cmax = self.construct_first_sol_fast(rule=rule)
                if cmax < best_cmax:
                    best_cmax = cmax
                    best_sol = sol
                    best_rule = rule

            self.first_sol = best_sol
            print(f"Best fast rule: {best_rule} (Cmax = {best_cmax})")
            return best_sol
        for algorithm in ["AMCC1", "AMCC2", "SMCP", "SMBP", "SMSP"]:
            sol = self.construct_first_sol(algorithm)
            if sol is not None:
                self.first_sol = sol
                return sol
        raise InitialSolutionNotFound("Nie znaleziono rozwiązania początkowego!")

    def compute_lower_bounds(self):
        from scipy.sparse.csgraph import bellman_ford

        job_ids = [j for j in self.job_ops if j > 0]
        mach_ids = [m for m in self.machine_ops if m > 0]

        lb_job_sum = max(sum(self.time[op] for op in self.job_ops[j]) for j in job_ids)
        lb_mach_sum = max(sum(self.time[op] for op in self.machine_ops[m]) for m in mach_ids)

        csr = self.original_sol.graph_matrix.to_csgraph()
        heads = -bellman_ford(csr, directed=True, indices=(0,))[0]
        rev_dists = -bellman_ford(csr.T.tocsr(), directed=True, indices=(self.op_count + 1,))[0]
        tails = [rev_dists[u] - self.time[u] for u in range(self.op_count + 2)]

        lb_cp = heads[self.op_count + 1]
        lb_mach_ht = max(
            min(heads[op] for op in self.machine_ops[m])
            + sum(self.time[op] for op in self.machine_ops[m])
            + min(tails[op] for op in self.machine_ops[m])
            for m in mach_ids
        )
        return {
            "job_sum": lb_job_sum,
            "mach_sum": lb_mach_sum,
            "original_cp": lb_cp,
            "mach_head_tail": lb_mach_ht,
            "best_lb": max(lb_job_sum, lb_mach_sum, lb_cp, lb_mach_ht),
        }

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

    def apply_move_with_repair(self, sol, forced_move, max_repair_steps=6):
        """
        Method 2: Force `forced_move`, then break any resulting positive cycles by
        flipping conflicting alternative edges on the extracted cycle.

        Returns:
            (success, cmax, preds, applied_changes)
        If success is False, `sol` is restored to its original state.
        """
        applied = []  # stack of (move_index, change_tuple)
        locked = set()

        change = sol.make_move(
            forced_move, self.alternative_edges, self.time, self.no_wait_chain, self.no_wait_ops
        )
        applied.append((forced_move, change))
        locked.add(forced_move)

        for _ in range(max_repair_steps):
            cmax, preds = sol.fitness()
            if cmax < np.inf:
                return True, cmax, preds, applied

            cycle_edges = sol.graph_matrix.find_positive_cycle()
            if not cycle_edges:
                break

            cycle_alts = []
            seen = set()
            for edge in cycle_edges:
                if edge in self.alternative_of_edge:
                    alt_idx = self.alternative_of_edge[edge]
                    if alt_idx not in locked and alt_idx not in seen:
                        seen.add(alt_idx)
                        cycle_alts.append(alt_idx)

            if not cycle_alts:
                break

            # Greedy repair: check if any single cycle flip restores feasibility immediately
            for alt_idx in cycle_alts:
                ch = sol.make_move(
                    alt_idx, self.alternative_edges, self.time, self.no_wait_chain, self.no_wait_ops
                )
                f_test, p_test = sol.fitness()
                if f_test < np.inf:
                    applied.append((alt_idx, ch))
                    locked.add(alt_idx)
                    return True, f_test, p_test, applied
                sol.reverse_move(alt_idx, *ch, self.time)

            # Otherwise pick one alternative on the cycle and keep cascading
            chosen_alt = random.choice(cycle_alts)
            ch = sol.make_move(
                chosen_alt, self.alternative_edges, self.time, self.no_wait_chain, self.no_wait_ops
            )
            applied.append((chosen_alt, ch))
            locked.add(chosen_alt)

        # Failed within max_repair_steps -> revert all flips
        for move_idx, ch in reversed(applied):
            sol.reverse_move(move_idx, *ch, self.time)
        return False, np.inf, None, []

    def _compute_machine_ranks(self, sol):
        """
        Compute each operation's integer rank (0, 1, ...) on its machine based on
        selected edges in `sol`. Used as a sticky tie-breaker in Method 3 repair.
        """
        ranks = [0] * (self.op_count + 2)
        for m, ops in self.machine_ops.items():
            if m <= 0 or len(ops) <= 1:
                continue
            ops_set = set(ops)
            indeg = {op: 0 for op in ops}
            for u in ops:
                for v in sol.next_ops[u]:
                    if v in ops_set:
                        indeg[v] += 1
            for op in ops:
                ranks[op] = indeg[op]
        return ranks

    def _build_blocks_from_sol(self, sol, starts):
        """
        Partition real operations (1..op_count) into rigid scheduling blocks:
          - Loose op (no_wait_chain == 0) -> single-op block [op]
          - Strict chain (no_wait_chain == c > 0) -> rigid block in the topological
            order induced by `sol` (handles {...} nested inside [...] cleanly).
        """
        blocks = []
        op_to_block = [-1] * (self.op_count + 2)
        op_offsets = [0.0] * (self.op_count + 2)

        # Pre-collect fixed edges strictly inside each no-wait chain (safe for 0-duration ops)
        internal_fixed = defaultdict(list)
        for u, v in self.fixed_edges:
            if u == 0 or v == self.op_count + 1:
                continue
            cu = self.no_wait_chain[u]
            if cu > 0 and cu == self.no_wait_chain[v]:
                internal_fixed[cu].append((u, v))

        # 1. Create no-wait chain blocks
        for c in range(1, self.no_wait_chain_num + 1):
            chain_ops = self.no_wait_ops.get(c, [])
            if not chain_ops:
                continue
            chain_set = set(chain_ops)
            succ = {u: set() for u in chain_ops}
            indeg = {u: 0 for u in chain_ops}

            for u in chain_ops:
                for v in sol.next_ops[u]:
                    if v in chain_set and v not in succ[u]:
                        succ[u].add(v)
                        indeg[v] += 1
            for u, v in internal_fixed[c]:
                if u in chain_set and v in chain_set and v not in succ[u]:
                    succ[u].add(v)
                    indeg[v] += 1

            heap = [(starts[u], u) for u in chain_ops if indeg[u] == 0]
            heapq.heapify(heap)
            ordered = []
            while heap:
                _, u = heapq.heappop(heap)
                ordered.append(u)
                for v in succ[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        heapq.heappush(heap, (starts[v], v))

            if len(ordered) != len(chain_ops):
                ordered = sorted(chain_ops, key=lambda u: (starts[u], u))

            b_id = len(blocks)
            blocks.append(ordered)
            acc = 0.0
            for u in ordered:
                op_to_block[u] = b_id
                op_offsets[u] = acc
                acc += self.time[u]

        # 2. Create single-op blocks for loose operations
        for op in range(1, self.op_count + 1):
            if op_to_block[op] == -1:
                b_id = len(blocks)
                blocks.append([op])
                op_to_block[op] = b_id
                op_offsets[op] = 0.0

        # 3. Build block-level precedence DAG from fixed_edges
        n_blocks = len(blocks)
        block_preds = [{} for _ in range(n_blocks)]
        block_succ_sets = [set() for _ in range(n_blocks)]

        for u, v in self.fixed_edges:
            if u == 0 or v == self.op_count + 1:
                continue
            bu = op_to_block[u]
            bv = op_to_block[v]
            if bu == bv or bu < 0 or bv < 0:
                continue
            # Require: (S_b[bv] + off[v]) >= (S_b[bu] + off[u]) + time[u]
            req_delta = op_offsets[u] + self.time[u] - op_offsets[v]
            if bu not in block_preds[bv] or req_delta > block_preds[bv][bu]:
                block_preds[bv][bu] = req_delta
            block_succ_sets[bu].add(bv)

        block_succs = [list(s) for s in block_succ_sets]
        return blocks, op_to_block, op_offsets, block_preds, block_succs

    def repair_topological_reconstruction(self, sol, starts=None):
        """
        Method 3: Topological Unrolling / Active Schedule Reconstruction.
        1. Extract relaxed pseudo-start-times from `sol`.
        2. Group loose ops and strict no-wait chains into rigid blocks.
        3. Schedule blocks left-to-right in topological priority order using the
           dive's relaxed start times (tie-break: current machine sequence, job id),
           enforcing both machine and same-job no-overlap constraints.
        4. Re-encode start times back into a new Solution and compute Hamming distance.

        Returns:
            (repaired_sol, cmax, violation, preds, hamming_dist)
            On failure returns (None, np.inf, np.inf, None, 0).
        """
        if starts is None:
            starts = sol.get_relaxed_start_times()
        if starts is None or not np.all(np.isfinite(starts)):
            return None, np.inf, np.inf, None, 0

        machine_ranks = self._compute_machine_ranks(sol)
        blocks, _, op_offsets, block_preds, block_succs = self._build_blocks_from_sol(sol, starts)
        n_blocks = len(blocks)

        machine_intervals = defaultdict(list)  # machine -> sorted list of (start, end)
        job_intervals = defaultdict(list)      # job -> sorted list of (start, end)

        def find_leftmost_block_start(block_ops, earliest_start):
            t = earliest_start
            while True:
                conflict = False
                for op in block_ops:
                    off = op_offsets[op]
                    s_op = t + off
                    e_op = s_op + self.time[op]
                    if e_op <= s_op + 1e-12:
                        continue  # zero-duration op occupies no interval

                    m = self.machine[op]
                    for b_start, b_end in machine_intervals[m]:
                        if b_start >= e_op - 1e-12:
                            break
                        if b_end > s_op + 1e-12:
                            t = max(t, b_end - off)
                            conflict = True
                            break
                    if conflict:
                        break

                    j = self.job[op]
                    for b_start, b_end in job_intervals[j]:
                        if b_start >= e_op - 1e-12:
                            break
                        if b_end > s_op + 1e-12:
                            t = max(t, b_end - off)
                            conflict = True
                            break
                    if conflict:
                        break

                if not conflict:
                    return t

        def block_priority(b_id):
            b_ops = blocks[b_id]
            first_op = b_ops[0]
            min_rank = min(machine_ranks[op] for op in b_ops)
            return (round(float(starts[first_op]), 9), min_rank, self.job[first_op], first_op, b_id)

        indeg = [len(block_preds[b]) for b in range(n_blocks)]
        ready = [block_priority(b) for b in range(n_blocks) if indeg[b] == 0]
        heapq.heapify(ready)

        block_start = [0.0] * n_blocks
        start_times = [0.0] * (self.op_count + 2)
        scheduled_count = 0

        while ready:
            _, _, _, _, b_id = heapq.heappop(ready)
            b_ops = blocks[b_id]
            earliest_start = max(
                (block_start[p] + delta for p, delta in block_preds[b_id].items()),
                default=0.0,
            )
            t = find_leftmost_block_start(b_ops, earliest_start)
            block_start[b_id] = t
            scheduled_count += 1

            for op in b_ops:
                s_op = t + op_offsets[op]
                e_op = s_op + self.time[op]
                start_times[op] = s_op
                if e_op > s_op + 1e-12:
                    insort(machine_intervals[self.machine[op]], (s_op, e_op))
                    insort(job_intervals[self.job[op]], (s_op, e_op))

            for succ_b in block_succs[b_id]:
                indeg[succ_b] -= 1
                if indeg[succ_b] == 0:
                    heapq.heappush(ready, block_priority(succ_b))

        if scheduled_count != n_blocks:
            return None, np.inf, np.inf, None, 0

        cmax = max(
            (start_times[op] + self.time[op] for op in range(1, self.op_count + 1)),
            default=0.0,
        )
        start_times[self.op_count + 1] = cmax

        # Re-encode conflict-free start times into the alternative graph
        repaired_sol = deepcopy(self.original_sol)
        old_binary = list(sol.binary_list)
        for alt_idx, (list_a, list_b) in enumerate(self.alternative_edges):
            a_ok = all(start_times[u] + self.time[u] <= start_times[v] + 1e-9 for u, v in list_a)
            b_ok = all(start_times[u] + self.time[u] <= start_times[v] + 1e-9 for u, v in list_b)

            if a_ok and not b_ok:
                choice = 0
            elif b_ok and not a_ok:
                choice = 1
            elif a_ok and b_ok:
                choice = old_binary[alt_idx] if old_binary[alt_idx] in (0, 1) else 0
            else:
                u, v = list_a[0]
                choice = 0 if start_times[u] <= start_times[v] else 1

            repaired_sol.make_move(
                alt_idx,
                self.alternative_edges,
                self.time,
                self.no_wait_chain,
                self.no_wait_ops,
                new_choice=choice,
            )

        r_cmax, r_preds = repaired_sol.fitness()
        if r_cmax == np.inf:
            return None, np.inf, np.inf, None, 0

        hamming_dist = sum(a != b for a, b in zip(old_binary, repaired_sol.binary_list))
        return repaired_sol, r_cmax, 0.0, r_preds, hamming_dist

    def _adjacent_repair_alternatives(self, sol, critical_path=None):
        """
        Adjacent machine alternatives (avoids ~90% cyclic transitive pairs),
        prioritizing pairs adjacent to currently violated no-wait edges.
        (Kept for comparison experiments.)
        """
        starts = sol.get_relaxed_start_times()
        violated_ops = set()
        for edges in sol.back_edges.values():
            for j, i in edges:
                if starts[j] - (starts[i] + self.time[i]) > 1e-9:
                    violated_ops.add(i)
                    violated_ops.add(j)

        cp_set = set(self.get_neighbours(critical_path)) if critical_path else set()
        priority, cp_other, other = [], [], []

        for ops in self.machine_ops.values():
            ordered = sorted(ops, key=lambda op: starts[op])
            for k in range(len(ordered) - 1):
                u, v = ordered[k], ordered[k + 1]
                if self.job[u] == self.job[v]:
                    continue
                alt_idx = self.alternative_of_edge.get((u, v))
                if alt_idx is None:
                    continue
                if u in violated_ops or v in violated_ops:
                    priority.append(alt_idx)
                elif alt_idx in cp_set:
                    cp_other.append(alt_idx)
                else:
                    other.append(alt_idx)

        random.shuffle(priority)
        random.shuffle(cp_other)
        random.shuffle(other)
        return priority + cp_other + other

    def _sample_valid_neighbours(
            self, sol, pool, lam, target_valid=15, max_evals=30, tabu=None, shuffle=True
    ):
        """
        Evaluate at most `max_evals` random candidates from `pool` using relaxed_fitness only
        (no expensive cycle-breaking repair inside sampling).
        Stops early as soon as `target_valid` forward-acyclic moves are collected.

        Returns (sorted_candidates, skipped_forward_cycles).
        Each candidate tuple is: (score, cmax, viol, move_idx, preds, applied_indices).
        """
        order = list(pool)
        if shuffle:
            random.shuffle(order)
        res = []
        skipped_cycles = 0

        for n in order[:max_evals]:
            change = sol.make_move(
                n, self.alternative_edges, self.time, self.no_wait_chain, self.no_wait_ops
            )
            cmax, viol, preds = sol.relaxed_fitness(self.time)
            sol.reverse_move(n, *change, self.time)

            if cmax == np.inf:
                skipped_cycles += 1
                continue

            score = cmax + lam * viol
            res.append((score, cmax, viol, n, preds, [n]))

            if len(res) >= target_valid and (tabu is None or any(c[3] not in tabu for c in res)):
                break

        res.sort(key=lambda t: (t[0], random.random()))
        return res, skipped_cycles

    def _try_repair_fallback(self, sol, all_alternatives, max_attempts=10, max_repair_steps=6):
        """
        Last resort: only called when EVERY alternative in `all_alternatives` causes a
        forward cycle as a single flip. Tries cycle-breaking repair on up to `max_attempts`
        random alternatives and returns the first feasible compound move found.
        """
        pool = list(all_alternatives)
        random.shuffle(pool)
        for n in pool[:max_attempts]:
            ok, r_cmax, r_preds, applied = self.apply_move_with_repair(
                sol, n, max_repair_steps=max_repair_steps
            )
            if ok:
                applied_indices = [m for m, _ in applied]
                for move_idx, ch in reversed(applied):
                    sol.reverse_move(move_idx, *ch, self.time)
                return (r_cmax, r_cmax, 0.0, n, r_preds, applied_indices)
        return None

    def _adjacent_dive_alternatives(self, sol):
        """
        Return adjacent machine alternative indices sorted so moves most likely
        to violate a no-wait edge come first (no wasted transitive clique cycles).
        """
        starts = sol.get_relaxed_start_times()
        has_nw_pred = set()
        has_nw_succ = set()
        for edges in sol.back_edges.values():
            for later, earlier in edges:
                has_nw_pred.add(later)
                has_nw_succ.add(earlier)

        priority, fallback = [], []
        for ops in self.machine_ops.values():
            ordered = sorted(ops, key=lambda op: starts[op])
            for i in range(len(ordered) - 1):
                u, v = ordered[i], ordered[i + 1]
                if self.job[u] == self.job[v]:
                    continue
                alt_idx = self.alternative_of_edge.get((u, v))
                if alt_idx is None:
                    continue
                # Flipping (u, v) pushes u later and pulls v earlier
                if u in has_nw_pred or v in has_nw_succ:
                    priority.append(alt_idx)
                elif self.no_wait_chain[u] > 0 or self.no_wait_chain[v] > 0:
                    fallback.append(alt_idx)

        random.shuffle(priority)
        random.shuffle(fallback)
        return priority + fallback

    def oscillation_tabu_search(
        self,
        start_sol,
        max_iter=20000,
        time_limit=300,
        tabu_tenure=15,
        lam_init=1.0,
        lam_min=0.05,
        lam_max=1000.0,
        lam_inc=1.5,
        lam_dec=0.8,
        update_interval=5,
        sample_size=15,
        max_evals=30,
        osc_patience=10,
        dive_steps=3,
        max_repair_steps=6,
        tabu_clear_threshold=None,
        verbose=True,
        label="osc-ts",
    ):
        """
        Strategic Oscillation Tabu Search with post-dive Method 3 repair:
        1. Feasible Tabu Search on critical-path neighbours.
        2. Trigger a dive after `osc_patience` iterations without improving `best_fit`
           (or when no feasible non-tabu/aspirated critical-path move exists).
        3. Dive for `dive_steps` moves into the infeasible region.
        4. After the dive completes (if infeasible), repair once using Method 3
           (topological reconstruction) and log the Hamming distance.
        5. Resume feasible Tabu Search from the repaired solution.
        """
        self._t0 = time.time()
        out_of_time = lambda: time_limit is not None and (time.time() - self._t0) > time_limit

        curr_sol = deepcopy(start_sol)
        cmax, viol, preds = curr_sol.relaxed_fitness(self.time)
        if cmax == np.inf:
            raise ValueError("Start solution contains a forward (non no-wait) cycle.")

        lam = lam_init
        curr_score = cmax + lam * viol
        critical_path = make_path_from_preds(preds, 0, self.op_count + 1)

        if viol <= 1e-9:
            best_sol = deepcopy(curr_sol)
            best_fit = cmax
            mode = "feasible"
        else:
            best_sol = None
            best_fit = np.inf
            mode = "repair"

        self.best_sol = best_sol
        self.best_fitness = best_fit
        self.events = []
        self.tabu_runs = []

        run = {
            "label": label,
            "start_fitness": cmax,
            "makespans": array("d", [cmax]),
            "scores": array("d", [curr_score]),
            "violations": array("d", [viol]),
            "lambdas": array("d", [lam]),
            "modes": [mode],
            "jumps": [],
            "jump_causes": [],
            "aspirated": 0,
            "oldest_tabu": 0,
            "infeasible": 0,
            "repaired_moves": 0,
            "method3_repairs": 0,
            "hamming_dists": [],
            "hamming_total_dists": [],
            "repair_logs": [],
            "feasible_steps": 0,
            "infeasible_steps": 0,
            "dives": 0,
            "restarts": 0,
            "end_reason": "max_iter",
            "best": best_fit,
            "iterations": 0,
        }
        best_sig = tuple(curr_sol.binary_list) if viol <= 1e-9 else None
        run["best_matches"] = []  # list of (iter_num, is_same_as_first_best)
        self.tabu_runs.append(run)

        tabu = deque(maxlen=tabu_tenure)
        all_alternatives = list(range(len(curr_sol.binary_list)))
        n_alts = len(all_alternatives)
        nowait_alternatives = [
            i for i, (list_a, list_b) in enumerate(self.alternative_edges)
            if any(self.no_wait_chain[u] > 0 or self.no_wait_chain[v] > 0 for u, v in list_a)
        ]

        iter_num = 0
        no_improv_streak = 0
        dive_left = 0
        dive_start_binary = None
        feasible_streak = 0

        def pick_best(candidates):
            for score, c_cmax, c_viol, n, c_preds, applied_indices in candidates:
                is_aspirated = (c_viol <= 1e-9 and c_cmax < best_fit)
                if n not in tabu or is_aspirated:
                    if n in tabu and is_aspirated:
                        run["aspirated"] += 1
                    return (score, c_cmax, c_viol, n, c_preds, applied_indices)
            return None

        if viol <= 1e-9 and best_fit <= self.lower_bound + 1e-9:
            run["end_reason"] = "lower_bound"
            run["best"] = best_fit
            run["iterations"] = 0
            return best_sol, best_fit

        while iter_num < max_iter and not out_of_time():
            iter_num += 1

            # --- Step 4: Repair ONLY after the dive has completed (Method 3) ---
            if mode == "repair":
                viol_before, cmax_before = viol, cmax
                repaired_sol, r_cmax, r_viol, r_preds, hamming_dist = (
                    self.repair_topological_reconstruction(curr_sol)
                )

                if repaired_sol is not None and r_cmax < np.inf and r_viol <= 1e-9:
                    hamming_total = (
                        sum(a != b for a, b in zip(dive_start_binary, repaired_sol.binary_list))
                        if dive_start_binary is not None
                        else hamming_dist
                    )
                    dive_start_binary = None

                    curr_sol = repaired_sol
                    cmax, viol, preds = r_cmax, r_viol, r_preds
                    critical_path = make_path_from_preds(preds, 0, self.op_count + 1)

                    run["method3_repairs"] += 1
                    run["feasible_steps"] += 1
                    run["hamming_dists"].append(hamming_dist)
                    run["hamming_total_dists"].append(hamming_total)
                    pct_rep = (100.0 * hamming_dist / n_alts) if n_alts else 0.0
                    pct_tot = (100.0 * hamming_total / n_alts) if n_alts else 0.0
                    run["repair_logs"].append({
                        "iter": iter_num,
                        "hamming": hamming_dist,
                        "hamming_total": hamming_total,
                        "total_alts": n_alts,
                        "hamming_pct": pct_rep,
                        "viol_before": viol_before,
                        "cmax_before": cmax_before,
                        "cmax_after": cmax,
                    })
                    run["jumps"].append(len(run["makespans"]))
                    run["jump_causes"].append("repair_method3")

                    if verbose:
                        print(
                            f"[iter {iter_num}] Method 3 repair: "
                            f"V={viol_before:.2f} -> 0.00 | "
                            f"Cmax={cmax_before:.2f} -> {cmax:.2f} | "
                            f"Hamming(repair)={hamming_dist}/{n_alts} ({pct_rep:.1f}%) | "
                            f"Hamming(dive+repair)={hamming_total}/{n_alts} ({pct_tot:.1f}%)"
                        )

                    if tabu_clear_threshold is not None and hamming_dist > tabu_clear_threshold:
                        tabu.clear()

                    # Check if the repaired solution is a new best feasible solution
                    if cmax < best_fit:
                        best_sol = deepcopy(curr_sol)
                        best_fit = cmax
                        best_sig = tuple(curr_sol.binary_list)
                        run["best_matches"] = []
                        self.best_sol = best_sol
                        self.best_fitness = best_fit
                        if best_fit <= self.lower_bound + 1e-9:
                            run["end_reason"] = "lower_bound"
                            run["makespans"].append(cmax)
                            run["scores"].append(cmax + lam * viol)
                            run["violations"].append(viol)
                            run["lambdas"].append(lam)
                            run["modes"].append("repair")
                            break
                    elif abs(cmax - best_fit) <= 1e-9:
                        is_same = (tuple(curr_sol.binary_list) == best_sig)
                        run["best_matches"].append((iter_num, is_same))

                    # Step 5: Resume feasible Tabu Search
                    mode = "feasible"
                    no_improv_streak = 0
                    feasible_streak = 0

                    run["makespans"].append(cmax)
                    run["scores"].append(cmax + lam * viol)
                    run["violations"].append(viol)
                    run["lambdas"].append(lam)
                    run["modes"].append(mode)
                    continue

                # Safety fallback if reconstruction ever fails
                if best_sol is not None:
                    curr_sol = deepcopy(best_sol)
                    applied = self._perturb(curr_sol, n_moves=3)
                    cmax, viol, preds = curr_sol.relaxed_fitness(self.time)
                    if cmax < np.inf:
                        critical_path = make_path_from_preds(preds, 0, self.op_count + 1)
                        tabu.clear()
                        for m in applied:
                            tabu.append(m)
                        dive_start_binary = None
                        mode = "feasible" if viol <= 1e-9 else "repair"
                        no_improv_streak = 0
                        run["restarts"] += 1
                        run["jumps"].append(len(run["makespans"]))
                        run["jump_causes"].append("restart_repair_failed")
                        continue
                run["end_reason"] = "no_move"
                break

            chosen = None
            cands = []

            # --- Step 1: Feasible Tabu Search on critical_path ---
            if mode == "feasible":
                cp_pool = self.get_neighbours(critical_path)
                if not cp_pool:
                    mode = "dive"
                    dive_left = max(1, dive_steps)
                    dive_start_binary = list(curr_sol.binary_list)
                    no_improv_streak = 0
                    run["dives"] += 1
                    run["jumps"].append(len(run["makespans"]))
                    run["jump_causes"].append("dive_cp_empty")
                else:
                    cands, skipped = self._sample_valid_neighbours(
                        curr_sol, cp_pool, lam,
                        target_valid=sample_size, max_evals=max_evals, tabu=tabu,
                    )
                    run["infeasible"] += skipped

                    has_feasible_cp = any(
                        c[2] <= 1e-9 and (c[3] not in tabu or c[1] < best_fit)
                        for c in cands
                    )
                    if not has_feasible_cp:
                        mode = "dive"
                        dive_left = max(1, dive_steps)
                        dive_start_binary = list(curr_sol.binary_list)
                        no_improv_streak = 0
                        run["dives"] += 1
                        run["jumps"].append(len(run["makespans"]))
                        run["jump_causes"].append("dive_cp_infeasible")
                    else:
                        chosen = pick_best([c for c in cands if c[2] <= 1e-9])

            # --- Step 3: Dive moves into infeasible region ---
            if chosen is None and mode == "dive":
                dive_pool = self._adjacent_dive_alternatives(curr_sol)
                use_shuffle = False
                if not dive_pool:
                    dive_pool = nowait_alternatives or all_alternatives
                    use_shuffle = True

                cands, skipped = self._sample_valid_neighbours(
                    curr_sol,
                    dive_pool,
                    lam,
                    target_valid=sample_size,
                    max_evals=max_evals,
                    tabu=tabu,
                    shuffle=use_shuffle,
                )
                run["infeasible"] += skipped

                infeas_non_tabu = [c for c in cands if c[2] > 1e-9 and c[3] not in tabu]
                if infeas_non_tabu:
                    # Force the least-damaging infeasible move to cross into infeasible space
                    infeas_non_tabu.sort(key=lambda c: c[2])  # smallest violation V first
                    chosen = infeas_non_tabu[0]
                else:
                    chosen = pick_best(cands)

            # --- Fallback: if the sample had ZERO forward-acyclic moves, check full neighbourhood ---
            if chosen is None and not cands:
                full_cands, full_skipped = self._sample_valid_neighbours(
                    curr_sol, all_alternatives, lam,
                    target_valid=1, max_evals=len(all_alternatives), tabu=tabu,
                )
                run["infeasible"] += full_skipped
                if full_cands:
                    cands = full_cands
                    chosen = pick_best(cands)
                else:
                    # Every single-arc flip creates a forward cycle -> Method 2 fallback
                    repaired = self._try_repair_fallback(
                        curr_sol, all_alternatives, max_attempts=10, max_repair_steps=max_repair_steps
                    )
                    if repaired is not None:
                        chosen = repaired
                        run["repaired_moves"] += 1
                        run["jumps"].append(len(run["makespans"]))
                        run["jump_causes"].append("cycle_repair")
                    elif best_sol is not None:
                        # Last-ditch restart from best_sol with a small kick
                        curr_sol = deepcopy(best_sol)
                        applied = self._perturb(curr_sol, n_moves=3)
                        cmax, viol, preds = curr_sol.relaxed_fitness(self.time)
                        if cmax < np.inf:
                            critical_path = make_path_from_preds(preds, 0, self.op_count + 1)
                            tabu.clear()
                            for m in applied:
                                tabu.append(m)
                            dive_start_binary = None
                            mode = "feasible" if viol <= 1e-9 else "repair"
                            no_improv_streak = 0
                            run["restarts"] += 1
                            run["jumps"].append(len(run["makespans"]))
                            run["jump_causes"].append("restart_no_move")
                            continue
                        run["end_reason"] = "no_move"
                        break
                    else:
                        run["end_reason"] = "no_move"
                        break

            # If cands exist but all were tabu, allow oldest tabu as a last resort
            if chosen is None and cands:
                chosen = min(cands, key=lambda c: tabu.index(c[3]) if c[3] in tabu else -1)
                run["oldest_tabu"] += 1

            # --- Apply move (single flip OR compound repair cascade) ---
            _, cmax, viol, move_n, preds, applied_indices = chosen
            for m_idx in applied_indices:
                curr_sol.make_move(
                    m_idx, self.alternative_edges, self.time, self.no_wait_chain, self.no_wait_ops
                )
                tabu.append(m_idx)

            critical_path = make_path_from_preds(preds, 0, self.op_count + 1)

            # --- Update feasibility stats & best feasible solution ---
            if viol <= 1e-9:
                run["feasible_steps"] += 1
                feasible_streak += 1
                if cmax < best_fit:
                    best_sol = deepcopy(curr_sol)
                    best_fit = cmax
                    best_sig = tuple(curr_sol.binary_list)
                    run["best_matches"] = []
                    self.best_sol = best_sol
                    self.best_fitness = best_fit
                    no_improv_streak = 0
                    if best_fit <= self.lower_bound + 1e-9:
                        run["end_reason"] = "lower_bound"
                        run["makespans"].append(cmax)
                        run["scores"].append(cmax + lam * viol)
                        run["violations"].append(viol)
                        run["lambdas"].append(lam)
                        run["modes"].append(mode)
                        break
                elif abs(cmax - best_fit) <= 1e-9:
                    is_same = (tuple(curr_sol.binary_list) == best_sig)
                    run["best_matches"].append((iter_num, is_same))
                    no_improv_streak += 1
                else:
                    no_improv_streak += 1
            else:
                run["infeasible_steps"] += 1
                feasible_streak = 0
                no_improv_streak += 1

            # --- Mode transitions ---
            if mode == "feasible":
                if feasible_streak >= update_interval:
                    lam = max(lam * lam_dec, lam_min)
                    feasible_streak = 0
                # Step 2: Trigger dive after stalling in feasible search
                if no_improv_streak >= osc_patience:
                    mode = "dive"
                    dive_left = max(1, dive_steps)
                    dive_start_binary = list(curr_sol.binary_list)
                    no_improv_streak = 0
                    run["dives"] += 1
                    run["jumps"].append(len(run["makespans"]))
                    run["jump_causes"].append("dive_patience")

            elif mode == "dive":
                dive_left -= 1
                if dive_left <= 0:
                    # Dive completed: trigger Method 3 repair only if currently infeasible
                    if viol > 1e-9:
                        mode = "repair"
                    else:
                        dive_start_binary = None
                        mode = "feasible"
                        no_improv_streak = 0

            curr_score = cmax + lam * viol
            run["makespans"].append(cmax)
            run["scores"].append(curr_score)
            run["violations"].append(viol)
            run["lambdas"].append(lam)
            run["modes"].append(mode)

        if out_of_time():
            run["end_reason"] = "time"

        run["best"] = best_fit
        run["iterations"] = iter_num
        self.best_sol = best_sol
        self.best_fitness = best_fit
        return best_sol, best_fit
