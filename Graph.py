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

    def bellman_ford(self, node_i, node_j):
        csr_graph = self.to_csgraph()
        try:
            min_dist_from_i = bellman_ford(csr_graph, directed=True, indices=(node_i,))
        except PositiveCycleError:
            return False, np.inf
        return True, -min_dist_from_i[0][node_j]

    def __repr__(self):
        return str(self.to_csgraph())
