#!/usr/bin/python
# -*- coding: utf-8 -*-

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import bellman_ford
from scipy.sparse.csgraph import NegativeCycleError as PositiveCycleError


class Graph:

    def __init__(self, shape):
        self.shape = shape
        self.data = {}

    def get_edge(self, index):
        if not self.check_index(index):
            raise IndexError("Index out of bounds")
        return -self.data.get(index, -np.inf)

    def add_edge(self, index, value):
        if not self.check_index(index):
            raise IndexError("Index out of bounds")
        self.data[index] = -value

    def del_edge(self, index):
        self.data.pop(index)

    def check_index(self, index):
        return len(index) == 2 and 0 <= index[0] < self.shape[0] and 0 <= index[1] < self.shape[1]

    def to_csgraph(self):
        if not self.data:
            return csr_array(self.shape, dtype=float)
        coords = np.array(list(self.data.keys()), dtype=int)
        weights = np.array(list(self.data.values()), dtype=float)
        return csr_array((weights, (coords[:, 0], coords[:, 1])), shape=self.shape)

    def matrix_bellman_ford(self):
        csr_graph = self.to_csgraph()
        try:
            min_dist_matrix = bellman_ford(csr_graph, directed=True)
        except PositiveCycleError:
            return False, None
        return True, np.negative(min_dist_matrix)

    def max_dist_bellman_ford(self, node_i, node_j, pred):
        csr_graph = self.to_csgraph()
        try:
            result = bellman_ford(csr_graph, directed=True, indices=(node_i,), return_predecessors=pred)
        except PositiveCycleError:
            return False, np.inf, None
        if pred:
            min_dist_from_i, preds = result
            return True, -min_dist_from_i[0][node_j], preds[0]
        else:
            min_dist_from_i = result
            return True, -min_dist_from_i[0][node_j]

    def find_positive_cycle(self):
        """
        Return a list of edges (u, v) forming a positive cycle in the original graph,
        or None if the graph has no positive cycles.
        """
        n = self.shape[0]
        dist = [0.0] * n
        parent = [-1] * n
        edges = list(self.data.items())  # ((u, v), -weight)

        last_updated = -1
        for _ in range(n):
            last_updated = -1
            for (u, v), w in edges:
                if dist[u] + w < dist[v] - 1e-12:
                    dist[v] = dist[u] + w
                    parent[v] = u
                    last_updated = v
            if last_updated == -1:
                return None  # No positive cycle

        # Walk back n steps to guarantee we land inside the cycle
        v = last_updated
        for _ in range(n):
            v = parent[v]

        cycle_edges = []
        curr = v
        while True:
            prev = parent[curr]
            cycle_edges.append((prev, curr))
            curr = prev
            if curr == v:
                break
        cycle_edges.reverse()
        return cycle_edges

    def __repr__(self):
        return str(self.to_csgraph())
