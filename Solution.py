#!/usr/bin/python
# -*- coding: utf-8 -*-
from Graph import Graph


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
    def __init__(self, op_count, alternative_count, nw_chain_num):
        self.op_count = op_count
        self.binary_list = [-1] * alternative_count
        self.graph_matrix = Graph((op_count + 2, op_count + 2))
        self.next_ops = [[]]
        self.prev_ops = [[]]
        self.back_edges = {nw_chain: set() for nw_chain in range(1, nw_chain_num + 1)}

    def add_edge(self, edge, value):
        tail = edge[0]
        head = edge[1]
        self.graph_matrix.add_edge((tail, head), value)
        self.next_ops[tail].append(head)
        self.prev_ops[head].append(tail)

    def del_edge(self, edge):
        tail = edge[0]
        head = edge[1]
        self.graph_matrix.del_edge((tail, head))
        self.next_ops[tail].remove(head)
        self.prev_ops[head].remove(tail)

    def assign_fixed_edges(self, fixed_edges, time):
        for edge in fixed_edges:
            tail = edge[0]
            self.add_edge(edge, time[tail])

    def get_nw_order(self, nw_ops):
        prev_num = {node: 0 for node in nw_ops}

        for node in nw_ops:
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
        edge_set = prev_back_edges.union([prev_back_edges, new_back_edges])
        edges_to_add = []
        edges_to_delete = []
        for edge in edge_set:
            if edge in prev_back_edges and edge not in new_back_edges:
                edges_to_delete.append(edge)
            elif edge not in prev_back_edges and edge in new_back_edges:
                edges_to_add.append(edge)
        for edge in edges_to_delete:
            self.del_edge(edge)
        for edge in edges_to_add:
            head = edge[1]
            self.add_edge(edge, -time[head])
        self.back_edges[nw_chain] = new_back_edges
        return edges_to_add, edges_to_delete, (nw_chain, prev_back_edges)

    def fitness(self):
        is_valid, max_dist = self.graph_matrix.bellman_ford(0, self.op_count + 1)
        return is_valid, max_dist

    def is_valid(self):
        is_valid, max_dist = self.graph_matrix.bellman_ford(0, self.op_count + 1)
        return is_valid

    def make_move(self, move_index, alternative_edges, time, nw_chain, nw_chain_ops):
        prev_choice = self.binary_list[move_index]
        new_choice = int(not prev_choice)
        alternative = alternative_edges[move_index]
        prev_edges = alternative[prev_choice]
        new_edges = alternative[new_choice]
        new_edge = new_edges[0]
        altered_chain = nw_chain[new_edge[0]]
        added_edges = []
        deleted_edges = []
        deleted_back_edges = None
        nw_alteration = None
        if altered_chain == 0 or altered_chain != nw_chain[new_edge[1]]:
            altered_chain = 0
        if altered_chain != 0:
            added, deleted, nw_alteration = self.change_nw_back_edges(altered_chain, nw_chain_ops[altered_chain], time)
            added_edges = added
            deleted_back_edges = deleted
        for edge in prev_edges:
            self.del_edge(edge)
        deleted_edges.extend(prev_edges)
        for edge in new_edges:
            tail = edge[0]
            self.add_edge(edge, time[tail])
        added_edges.extend(new_edges)
        return added_edges, deleted_edges, deleted_back_edges, nw_alteration

    def reverse_move(self, added_edges, deleted_edges, deleted_back_edeges, nw_alteration, time):
        for edge in added_edges:
            self.del_edge(edge)
        for edge in deleted_edges:
            tail = edge[0]
            self.add_edge(edge, time[tail])
        for edge in deleted_back_edeges:
            head = edge[1]
            self.add_edge(edge, -time[head])

        nw_chain, prev_back_edges = nw_alteration
        self.back_edges[nw_chain] = prev_back_edges







