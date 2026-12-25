#!/usr/bin/python
# -*- coding: utf-8 -*-
from Graph import Graph
import numpy as np

def get_edge_data(edge, back, time):
    if back:
        tail = edge[1]
        head = edge[0]
        value = -time[head]
    else:
        tail = edge[0]
        head = edge[1]
        value = time[tail]
    return tail, head, value


def get_order_sizes(order_num):
    order_sizes = [0] * (max(order_num.values()) + 1)
    for node in order_num.keys():
        order_sizes[order_num[node]] += 1
    return order_sizes


def get_back_edges(order_num, order_sizes):
    back_edges = set()
    single_nodes = {order: node for (node, order) in order_num.items() if order_sizes[order] == 1}
    for i in range(len(order_sizes) - 1):
        if order_sizes[i] == 1 and order_sizes[i + 1] == 1:
            back_edges.add((single_nodes[i + 1], single_nodes[i]))
    return back_edges

class Solution:
    def __init__(self, op_count, alternative_count, nw_chain_num, nw_chain_ops, fixed_edges, time):
        self.op_count = op_count
        self.binary_list = [-1] * alternative_count
        self.graph_matrix = Graph((op_count + 2, op_count + 2))
        self.next_ops = [set() for i in range(op_count + 2)]
        self.prev_ops = [set() for i in range(op_count + 2)]
        # print(self.next_ops)
        # print(self.prev_ops)
        self.assign_fixed_edges(fixed_edges, time)
        # print(self.next_ops)
        # print(self.prev_ops)
        self.back_edges = {nw_chain: self.get_new_back_edges(nw_chain_ops[nw_chain])
                           for nw_chain in range(1, nw_chain_num + 1)}
        for edges in self.back_edges.values():
            for edge in edges:
                self.add_edge(edge, -time[edge[1]])
        # print(self.back_edges)

    def reinitialize_self(self, fixed_edges, nw_chain_ops, time):
        self.graph_matrix = Graph((self.op_count + 2, self.op_count + 2))
        self.next_ops = [set() for i in range(self.op_count + 2)]
        self.prev_ops = [set() for i in range(self.op_count + 2)]
        self.assign_fixed_edges(fixed_edges, time)
        nw_chain_num = max(self.back_edges.keys())
        self.back_edges = {nw_chain: set() for nw_chain in range(1, nw_chain_num + 1)}
        self.back_edges = {nw_chain: self.get_new_back_edges(nw_chain_ops[nw_chain])
                           for nw_chain in range(1, nw_chain_num + 1)}

    def add_edge(self, edge, value):
        tail = edge[0]
        head = edge[1]
        self.graph_matrix.add_edge((tail, head), value)
        if value > 0:
            self.next_ops[tail].add(head)
            self.prev_ops[head].add(tail)

    def del_edge(self, edge):
        tail = edge[0]
        head = edge[1]
        value = self.graph_matrix.get_edge(edge)
        self.graph_matrix.del_edge((tail, head))
        if value > 0:
            self.next_ops[tail].remove(head)
            self.prev_ops[head].remove(tail)

    def assign_fixed_edges(self, fixed_edges, time):
        for edge in fixed_edges:
            tail = edge[0]
            self.add_edge(edge, time[tail])

    def get_nw_order(self, nw_ops):
        prev_num = {node: 0 for node in nw_ops}

        for node in nw_ops:
            # print("Prev_nodes: ", self.prev_ops[node])
            for prev_node in self.prev_ops[node]:
                if prev_node in nw_ops:
                    prev_num[node] += 1

        zero_prev_set = {node for node in nw_ops if prev_num[node] == 0}
        order_num = {node: 0 for node in nw_ops}

        while zero_prev_set:
            node = zero_prev_set.pop()
            for next_node in self.next_ops[node]:
                if next_node in nw_ops:
                    if order_num[next_node] <= order_num[node]:
                        order_num[next_node] = order_num[node] + 1

                    prev_num[next_node] -= 1
                    if prev_num[next_node] == 0:
                        zero_prev_set.add(next_node)

        return order_num

    def get_new_back_edges(self, nw_ops):
        new_order_num = self.get_nw_order(nw_ops)
        new_order_sizes = get_order_sizes(new_order_num)
        new_back_edges = get_back_edges(new_order_num, new_order_sizes)
        return new_back_edges

    def change_nw_back_edges(self, nw_chain, nw_ops, time):
        prev_back_edges = self.back_edges[nw_chain]
        new_back_edges = self.get_new_back_edges(nw_ops)
        edge_set = prev_back_edges | new_back_edges
        edges_to_add = []
        edges_to_delete = []
        for edge in edge_set:
            if edge in prev_back_edges and edge not in new_back_edges:
                edges_to_delete.append(edge)
            elif edge not in prev_back_edges and edge in new_back_edges:
                edges_to_add.append(edge)
        for edge in edges_to_delete:
            value = self.graph_matrix.get_edge(edge)
            if value < 0:
                self.del_edge(edge)
        for edge in edges_to_add:
            head = edge[1]
            self.add_edge(edge, -time[head])
        self.back_edges[nw_chain] = new_back_edges
        return edges_to_add, edges_to_delete, (nw_chain, prev_back_edges)

    def is_valid(self):
        is_valid, max_dist = self.graph_matrix.max_dist_bellman_ford(0, self.op_count + 1, pred=False)
        return is_valid

    def get_max_distance_matrix(self):
        is_valid, max_distance_matrix = self.graph_matrix.matrix_bellman_ford()
        return max_distance_matrix

    def get_max_path_through_edge(self, edge, time, max_dist_matrix):
        tail = edge[0]
        head = edge[1]
        value = time[edge[0]]
        max_dist_to_tail = max_dist_matrix[0][tail]
        max_dist_from_head = max_dist_matrix[head][self.op_count + 1]
        return max_dist_to_tail + value + max_dist_from_head

    def get_max_path_from_list(self, edge_list, time, max_dist_matrix):
        return max((self.get_max_path_through_edge(edge, time, max_dist_matrix) for edge in edge_list))

    def get_AMCC_pairs(self, left_alternatives, max_dist_matrix, time):
        score1 = {}
        score2 = {}
        better_choice = {}
        for index, alternative_pair in left_alternatives.items():
            list_a, list_b = alternative_pair
            max_path_a = self.get_max_path_from_list(list_a, time, max_dist_matrix)
            max_path_b = self.get_max_path_from_list(list_b, time, max_dist_matrix)
            score1[index] = max(max_path_a, max_path_b)
            score2[index] = min(max_path_a, max_path_b)
            better_choice[index] = int(max_path_a > max_path_b)
        max_score1 = max(score1.values())
        indexes = [key for key in score1.keys() if score1[key] == max_score1]
        return indexes, score2, better_choice

    def AMCC_version(self, left_alternatives, max_dist_matrix, time, version=1):
        indexes, score2, better_choice = self.get_AMCC_pairs(left_alternatives, max_dist_matrix, time)
        score2 = {key: value for (key, value) in score2.items() if key in indexes}
        if version == 1:
            best_move = min(score2, key=score2.get)
            best_choice = better_choice[best_move]
        else:
            best_move = max(score2, key=score2.get)
            best_choice = better_choice[best_move]
        return best_move, best_choice

    def SMCP(self, left_alternatives, max_dist_matrix, time):
        best_score = -np.inf
        best_move = None
        best_choice = 0
        for index, alternative_pair in left_alternatives.items():
            list_a, list_b = alternative_pair
            max_path_a = self.get_max_path_from_list(list_a, time, max_dist_matrix)
            max_path_b = self.get_max_path_from_list(list_b, time, max_dist_matrix)
            minimal_path = min(max_path_a, max_path_b)
            if minimal_path > best_score:
                best_score = minimal_path
                best_move = index
                best_choice = int(max_path_a > max_path_b)
        return best_move, best_choice

    def SMBP(self, left_alternatives, max_dist_matrix, time):
        best_score = np.inf
        best_move = None
        best_choice = 0
        for index, alternative_pair in left_alternatives.items():
            list_a, list_b = alternative_pair
            max_path_a = self.get_max_path_from_list(list_a, time, max_dist_matrix)
            max_path_b = self.get_max_path_from_list(list_b, time, max_dist_matrix)
            path_diff = abs(max_path_a - max_path_b)
            if path_diff < best_score:
                best_score = path_diff
                best_move = index
                best_choice = int(max_path_a > max_path_b)
        return best_move, best_choice

    def SMSP(self, left_alternatives, max_dist_matrix, time):
        best_score = -np.inf
        best_move = None
        best_choice = 0
        for index, alternative_pair in left_alternatives.items():
            list_a, list_b = alternative_pair
            max_path_a = self.get_max_path_from_list(list_a, time, max_dist_matrix)
            max_path_b = self.get_max_path_from_list(list_b, time, max_dist_matrix)
            path_sum = max_path_a + max_path_b
            if path_sum > best_score:
                best_score = path_sum
                best_move = index
                best_choice = int(max_path_a > max_path_b)
        return best_move, best_choice

    def get_best_move_and_choice(self, algorithm, left_alternatives, max_dist_matrix, time):
        if algorithm == "AMCC1":
            return self.AMCC_version(left_alternatives, max_dist_matrix, time, version=1)
        if algorithm == "AMCC2":
            return self.AMCC_version(left_alternatives, max_dist_matrix, time, version=2)
        if algorithm == "SMCP":
            return self.SMCP(left_alternatives, max_dist_matrix, time)
        if algorithm == "SMBP":
            return self.SMBP(left_alternatives, max_dist_matrix, time)
        if algorithm == "SMSP":
            return self.SMSP(left_alternatives, max_dist_matrix, time)

    def fitness(self):
        is_valid, max_dist, preds = self.graph_matrix.max_dist_bellman_ford(0, self.op_count + 1, pred=True)
        if is_valid:
            return max_dist, preds
        return np.inf, preds

    def relaxed_fitness(self, time):
        """
        Compute (cmax, violation, preds) while minimizing Bellman-Ford calls:
        1. First check the full graph (with back_edges) using regular fitness().
           If valid (no positive cycle), return (cmax, 0.0, preds) immediately — 1 BF call.
        2. Only if a positive cycle exists, temporarily remove negative-weight back_edges,
           run Bellman-Ford once on the relaxed graph to get start times and preds,
           compute total no-wait violation V, and restore back_edges — 2 BF calls total.
        """
        # Fast path: 1 Bellman-Ford call for feasible solutions
        cmax, preds = self.fitness()
        if cmax < np.inf:
            return cmax, 0.0, preds

        # Fallback: positive cycle detected -> relax negative back_edges
        removed = []
        for nw_chain, edges in self.back_edges.items():
            for edge in edges:
                val = self.graph_matrix.get_edge(edge)
                if val != -np.inf and val < 0:
                    self.graph_matrix.del_edge(edge)
                    removed.append((edge, val))

        csr_graph = self.graph_matrix.to_csgraph()
        from scipy.sparse.csgraph import bellman_ford
        from scipy.sparse.csgraph import NegativeCycleError as PositiveCycleError

        try:
            min_dists, r_preds = bellman_ford(
                csr_graph, directed=True, indices=(0,), return_predecessors=True
            )
            start_times = -min_dists[0]
            cmax = start_times[self.op_count + 1]
            preds = r_preds[0]
            valid = True
        except PositiveCycleError:
            start_times = None
            cmax = np.inf
            preds = None
            valid = False

        # Always restore back_edges
        for edge, val in removed:
            self.graph_matrix.add_edge(edge, val)

        if not valid:
            return np.inf, np.inf, None

        # Compute total no-wait violation V = sum(max(0, S_j - (S_i + t_i)))
        violation = 0.0
        for edge, _ in removed:
            j, i = edge[0], edge[1]
            wait = start_times[j] - (start_times[i] + time[i])
            if wait > 1e-9:
                violation += wait

        return cmax, violation, preds

    def make_move(self, move_index, alternative_edges, time, nw_chain, nw_chain_ops, new_choice=None):
        alternative = alternative_edges[move_index]
        prev_choice = self.binary_list[move_index]
        prev_edges = []
        if prev_choice != -1:
            new_choice = int(not prev_choice)
            prev_edges = alternative[prev_choice]
        new_edges = alternative[new_choice]
        new_edge = new_edges[0]
        altered_chain = nw_chain[new_edge[0]]
        added_edges = []
        deleted_edges = []
        deleted_back_edges = []
        nw_alteration = (0, None)
        for edge in prev_edges:
            self.del_edge(edge)
        deleted_edges.extend(prev_edges)
        for edge in new_edges:
            tail = edge[0]
            self.add_edge(edge, time[tail])
        added_edges.extend(new_edges)
        if altered_chain == 0 or altered_chain != nw_chain[new_edge[1]]:
            altered_chain = 0
        if altered_chain != 0:
            added, deleted, nw_alteration = self.change_nw_back_edges(altered_chain, nw_chain_ops[altered_chain], time)
            added_edges.extend(added)
            deleted_back_edges = deleted
        # print(deleted_back_edges)
        # print(deleted_edges)
        # print(added_edges)
        self.binary_list[move_index] = new_choice
        return added_edges, deleted_edges, deleted_back_edges, nw_alteration

    def reverse_move(self, move_index, added_edges, deleted_edges, deleted_back_edeges, nw_alteration, time):
        for edge in added_edges:
            self.del_edge(edge)
        for edge in deleted_edges:
            tail = edge[0]
            self.add_edge(edge, time[tail])
        for edge in deleted_back_edeges:
            head = edge[1]
            self.add_edge(edge, -time[head])

        nw_chain, prev_back_edges = nw_alteration
        if nw_chain != 0:
            self.back_edges[nw_chain] = prev_back_edges
        new_choice = self.binary_list[move_index]
        prev_choice = int(not new_choice)
        self.binary_list[move_index] = prev_choice

    def get_relaxed_start_times(self):
        """Return start times S_i (temporarily removing back_edges only if a positive cycle exists)."""
        from scipy.sparse.csgraph import bellman_ford, NegativeCycleError as PositiveCycleError

        try:
            min_dists = bellman_ford(self.graph_matrix.to_csgraph(), directed=True, indices=(0,))
            return -min_dists[0]
        except PositiveCycleError:
            removed = []
            for edges in self.back_edges.values():
                for edge in edges:
                    val = self.graph_matrix.get_edge(edge)
                    if val != np.inf and val < 0:
                        self.graph_matrix.del_edge(edge)
                        removed.append((edge, val))
            try:
                min_dists = bellman_ford(self.graph_matrix.to_csgraph(), directed=True, indices=(0,))
                return -min_dists[0]
            finally:
                for edge, val in removed:
                    self.graph_matrix.add_edge(edge, val)
