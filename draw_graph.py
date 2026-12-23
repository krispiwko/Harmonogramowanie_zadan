#!/usr/bin/python
# -*- coding: utf-8 -*-

# import igraph as ig
# import matplotlib.pyplot as plt
# from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


# def draw_graph(g, u, job, job_ops, no_wait_sets):
#
#     layout = bfs_layout(g, job, job_ops)
#     fig, ax = plt.subplots(figsize=(15, 15))
#
#     for node_set, edge_set in no_wait_sets:
#         coords = [layout[node] for node in node_set]
#         xi = [p[0] for p in coords]
#         yi = [p[1] for p in coords]
#         x0, x1 = min(xi), max(xi)
#         y0, y1 = min(yi), max(yi)
#         print(x0, x1, y0, y1)
#         pad = 0.25
#         x0, x1 = x0 - pad, x1 + pad
#         y0, y1 = y0 - pad, y1 + pad
#         print(x0, x1, y0, y1)
#
#         frame = FancyBboxPatch(
#             (x0, y0),
#             x1 - x0,
#             y1 - y0,
#             fill=False,
#             edgecolor="gray",
#             boxstyle="round,pad=0",
#             linewidth=2,
#             linestyle="--",
#             zorder=0,
#         )
#         ax.add_patch(frame)
#
#         for edge in edge_set:
#             print(edge)
#             box_center_x = (x1 + x0) / 2
#             box_center_y = (y1 + y0) / 2
#             edge_x0, edge_y0 = layout[edge]
#             edge_x1 = box_center_x
#             edge_y1 = 0
#             if edge_y0 < box_center_y:
#                 edge_y1 = y0
#             if edge_y0 > box_center_y:
#                 edge_y1 = y1
#             print(edge_x0, edge_y0, edge_x1, edge_y1)
#             arrow = FancyArrowPatch(
#                 (edge_x0, edge_y0),
#                 (edge_x1, edge_y1),
#                 arrowstyle="<->",
#                 color="gray",
#                 linestyle="--",
#                 linewidth=1.5,
#                 mutation_scale=12,
#                 zorder=-1,
#                 shrinkA=10,
#             )
#
#             ax.add_patch(arrow)
#
#     if len(u.get_adjlist()) != 0:
#         ig.plot(
#             u,
#             target=ax,
#             layout=layout,
#             vertex_size=0,
#             edge_width=2,
#             edge_color="gray",
#         )
#
#     ig.plot(
#         g,
#         target=ax,
#         layout=layout,
#         vertex_size=25,
#         vertex_color="lightblue",
#         vertex_label=list(range(g.vcount()))[:-1] + ["*"],
#         edge_width=2,
#         edge_color="black",
#         edge_arrow_size=10,
#         edge_arrow_width=10,
#     )
#
#
#     ax.axis('equal')
#     plt.show()
#
# from collections import deque
#
# def bfs_layout(g, job, job_ops, x_spacing=2.0, y_spacing=0.5, job_gap=-0.33):
#
#     n = g.vcount()
#
#     queue = deque([0])
#     dist_x = [-1] * n
#     dist_x[0] = 0
#     adj = [g.successors(v) for v in range(n)]
#
#     while queue:
#         curr_v = queue.popleft()
#         for succ in adj[curr_v]:
#             if dist_x[succ] == -1:
#                 dist_x[succ] = dist_x[curr_v] + 1
#                 queue.append(succ)
#
#
#
#
#
#     # max_dist_x = max(dist_x)
#     #
#     # job_max_dist_x = [max([dist_x[v] for v in job_ops[job_num]]) for job_num in range(1, len(job_ops))]
#     #
#     # ops_in_job_on_dist_x = [ [ [] for dist in range(job_max_dist_x[job_num])] for job_num in range(len(job_ops) - 1)]
#     # for job_num in range(1, len(job_ops)):
#     #     for dist in range(1, job_max_dist_x[job_num - 1] + 1):
#     #         for v in job_ops[job_num]:
#     #             if dist_x[v] == dist:
#     #                 ops_in_job_on_dist_x[job_num - 1][dist - 1].append(v)
#     #
#     # job_size_on_dist_x = [[len(ops_in_job_on_dist_x[job_num][dist]) for dist in range(job_max_dist_x[job_num])] for job_num in range(len(job_ops) - 1)]
#     # job_size_y = [max(job_size_on_dist_x[job_num]) for job_num in range(len(job_ops) - 1)]
#     #
#     # coords_x = [dist * x_spacing for dist in dist_x]
#     # coords_x[n - 1] = (max_dist_x + 1) * x_spacing
#     #
#     # coords_y = [0.0] * n
#     # job_start_y = 0.0
#     # for job_num in range(len(job_ops) - 1, 0, -1):
#     #     job_end_y = job_start_y + (int(job_size_y[job_num - 1]) + 1) * y_spacing
#     #     for dist in range(job_max_dist_x[job_num - 1]):
#     #         op_num = job_size_on_dist_x[job_num - 1][dist]
#     #         op_spacing = (job_end_y - job_start_y) / (op_num + 1)
#     #         curr_op_num = 0
#     #         for v in ops_in_job_on_dist_x[job_num - 1][dist]:
#     #             curr_op_num += 1
#     #             coords_y[v] = job_end_y - op_spacing * curr_op_num
#     #     job_start_y = job_end_y + job_gap
#     # mid_y = (job_start_y - job_gap) / 2
#     # coords_y[0] = mid_y
#     # coords_y[n - 1] = mid_y
#     # print(coords_y)
#
#
#     coords = [(coords_x[v], coords_y[v]) for v in range(n)]
#
#     return ig.Layout(coords)
#
#
#
#

import graphviz
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


def make_time_label(op_id, negative=False):
    prefix = "-" if negative else ""
    return f'<{prefix}<FONT POINT-SIZE="12"><I>t</I></FONT><SUB><FONT POINT-SIZE="8">{op_id}</FONT></SUB>>'


def draw_graph(
        path,
        node_num,
        c_edges,
        d_edges,
        back_edges,
        hierarchy,
        machine,
        time,
        time_num=False
):
    def assign_label(tail, head, negative=False):
        if 1 <= tail <= node_num:
            if not time_num:
                if negative:
                    return make_time_label(head, negative)
                return make_time_label(tail)
            else:
                if negative:
                    return str(-time[head])
                return str(time[tail])
        else:
            return "0"

    # Inicjalizacja grafu
    dot = graphviz.Digraph(comment="Harmonogram - Zagnieżdżone Klastry", engine="dot")
    dot.attr(rankdir="LR", size="20,20")
    dot.attr('node', fontname='Arial', fontsize='10')
    dot.attr(nodesep="0.6", outputorder="nodesfirst")
    dot.attr(ranksep="1.0")

    # Wierzchołek początkowy (0) - poza klastrami
    dot.node("0", label="START", shape="circle", style="filled", fillcolor="lightgreen",
             width="0.7", height="0.7", fixedsize="true")

    palette = plt.colormaps['Pastel1']
    max_machine = max(machine)

    # Tworzenie zagnieżdżonych klastrów
    for job_num, nw_chain_num_dict in hierarchy.items():
        # Zewnętrzny klaster (Główna grupa)
        with dot.subgraph(name=f'cluster_glowna_{job_num}') as outer:
            outer.attr(label=f'Zadanie {job_num}', style='rounded', color='grey50', bgcolor='#f1f3f5', labeljust="l",
                       labelloc="b")
            outer.attr('node', shape='box', style='rounded,filled', width='0.4', height='0.3')

            # Jeśli w pod_dict jest klucz 0, to zadania trafiają bezpośrednio do głównej grupy (bez podramki)
            if 0 in nw_chain_num_dict:
                for w in nw_chain_num_dict[0]:
                    color_rgba = palette(machine[w] / max_machine)
                    color_hex = mcolors.to_hex(color_rgba)
                    outer.node(str(w), label=f'<<I><FONT POINT-SIZE="15">o</FONT></I><SUB><FONT POINT-SIZE="9">{w}</FONT></SUB>>',
                               fillcolor=color_hex)

            # Wewnętrzne klastry dla podgrup (> 0)
            for nw_chain_num, nw_chain_group in nw_chain_num_dict.items():
                if nw_chain_num != 0:
                    with outer.subgraph(name=f'cluster_pod_{job_num}_{nw_chain_num}') as inner:
                        inner.attr(label=f'Łańcuch no-wait {nw_chain_num}', style='rounded,dashed', color='grey70',
                                   bgcolor='#ffffff', labeljust="l", labelloc="b")
                        inner.attr('node', shape='box', style='rounded,filled', width='0.4', height='0.3')
                        for w in nw_chain_group:
                            color_rgba = palette(machine[w] / max_machine)
                            color_hex = mcolors.to_hex(color_rgba)
                            inner.node(str(w), label=f'<<I><FONT POINT-SIZE="15">o</FONT></I><SUB><FONT POINT-SIZE="9">{w}</FONT></SUB>>',
                                       fillcolor=color_hex)

    # Wierzchołek końcowy - poza klastrami
    dot.node(str(node_num + 1), label=f'KONIEC', shape="circle", style="filled", fillcolor="lightcoral",
             width="0.7", height="0.7", fixedsize="true")

    label_built = {u: False for u in range(node_num + 1)}
    # Krawędzie konjunktywne
    for u, v in c_edges:

        t_port = "e"
        h_port = "w"
        if u == 0:
            t_port = "_"
        if v == node_num + 1:
            h_port = "_"

        edge_kwargs = {"tailport": t_port,
                       "headport": h_port,
                       }
        if not label_built[u]:
            edge_kwargs["taillabel"] = assign_label(u, v)
            edge_kwargs["labelangle"] = "45"
            edge_kwargs["labeldistance"] = "1.4"
            label_built[u] = True

        dot.edge(str(u), str(v), **edge_kwargs)

    # Krawędzie dysjunktywne (opcjonalnie bez etykiet, jak wcześniej)
    for u, v in d_edges:
        dot.edge(
            str(u),
            str(v),
            color="gray",
            style="dashed",
            constraint="false",
            penwidth="0.5",
            arrowsize="0.4",
        )

    # Krawędzie wsteczne ze znakiem minus przed t_v
    for u, v in back_edges:
        b_kwargs = {"color": "red",
                    "penwidth": "0.8",
                    "arrowsize": "0.6",
                    "tailport": "sw",
                    "headport": "se",
                    "taillabel": assign_label(u, v, negative=True),
                    "constraint": "false"
                    }
        dot.edge(str(u), str(v), **b_kwargs)
    # Renderowanie pliku
    output_path = dot.render(path, view=True, format="svg")
    print(f"Wygenerowano graf: {output_path}")
