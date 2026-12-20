# wavelet_functions.py

import general_functions as g_f
import numpy as np
import random
import matplotlib.pyplot as plt

from scipy import sparse
from pygsp import graphs, filters, plotting, utils
from tabulate import tabulate
from scipy.sparse import csgraph
from scipy.sparse.csgraph import connected_components, shortest_path
from dataclasses import dataclass, asdict, fields, is_dataclass

import wavelet_functions as wv_f


def single_node_event(
        G,
        config,
        event_nodes,
        background_x,
        wavelet_filter,
        background_filtered_x,
        report
    ):
    dev_rows, output_rows, rank_rows, top_rows = [], [], [], []
    increase_rows, ratio_rows, neighbors_ratio_rows = [], [], []
    background_rows, event_rows = [], []

    for event_node in event_nodes:
        print(f"\n=== Adding event at node: {event_node}")
        event_x = background_x.copy()  # we will use event_x as the background signal + events
        b = background_x[event_node]  # initial background signal value at event node, before adding the event
        if config.events.value_type == "absolute":
            event_x[event_node] = config.events.value  # replace event node with the event value, which is absolute
        elif config.events.value_type == "relative":
            event_x[event_node] = b * (1 + config.events.value)
        jump = event_x[event_node] - b  # jump from background to event value at the event node

        # Obtain the filtered event signal output
        event_filtered_x = wv_f.wv_filter(G, wavelet_filter, event_x, asdict(config), report)  # event signal output

        # Compute the atom with the center node at event node and compare with the change in the filtered signal
        atom_center_node = event_node
        delta_x = np.zeros(G.N);
        delta_x[atom_center_node] = config.events.value  # Value from YAML file (it should be 1.0 for a unit spike)
        atom_output_x = wv_f.wv_filter(G, wavelet_filter, delta_x, asdict(config),
                                       report)  # unit spike in x, as in step 2

        # due to filter linearity, the event_filtered_x = background_filtered_x + (jump * atom_output_X)
        # the difference between event_filtered_x and background_filtered_x should be equal to jump * atom_output_x
        # we want to confirm this is the case, so we compute the change in the filtered signal and compare it to jump * atom_output_x
        change_filtered_x = event_filtered_x - background_filtered_x  # The change between the event signal and the background signal, per band

        max_deviation = np.max(np.abs(change_filtered_x - jump * atom_output_x), axis=0)   # shape (Nf,) expect round-off

        # Print the summary for the atom center
        print(f"\n--Max deviation for event node {event_node}:")
        print(f"\n  Max deviation per band: {[f'{x:.6g}' for x in max_deviation]}")
        dev_rows.append([event_node, b, event_x[event_node], jump, *max_deviation])

        # Evaluate the filter output and whether the event is detected and where
        hops = shortest_path(G.W, unweighted=True,
                             indices=event_node)  # shape (N,) array of shortest path distances from the center node to all other nodes in the graph

        out_row, rank_row, top_row = [event_node], [event_node], [event_node]
        for band in range(config.wavelet.Nf):  # Evaluate bands ability to detect the event and its location
            atom_absolute_vals = np.abs(
                event_filtered_x[:, band])  # Absolute values of the event output signal for the band
            rank = 1 + np.count_nonzero(
                atom_absolute_vals > atom_absolute_vals[
                    event_node] + config.events.tie_tolerance)  # 1 = largest in the band

            top_node = int(np.argmax(atom_absolute_vals))  # Node with Maximum value in the band
            out_row.append(
                event_filtered_x[event_node, band])  # record the event output value at the center node for the band
            rank_row.append(rank)  # record the rank of the center node in the band
            top_row.append("event node" if top_node == event_node
                           else f"{top_node} ({int(hops[top_node])} hops)")
        output_rows.append(out_row)
        rank_rows.append(rank_row)
        top_rows.append(top_row)

        # collect bakground and event signal values at the event nodes
        background_rows.append([event_node, b, *background_filtered_x[event_node]])
        event_rows.append([event_node, event_x[event_node], *event_filtered_x[event_node]])

        # Evaluate energy of the event signal output at the event node for each band
        E_background = background_filtered_x ** 2  # Energy per node and band, no event (N, Nf)
        E_event = event_filtered_x ** 2  # Energy per node and band, with event

        node_background, node_event = E_background[event_node], E_event[
            event_node]  # Energy at the event node, per band
        neighbors = hops <= 1  # event node and its direct neighbors (1 hop away)
        neighbors_background, neighbors_event = np.sum(E_background[neighbors], axis=0), np.sum(E_event[neighbors],
                                                                                                axis=0)

        increase_rows.append(
            [event_node, *(node_event - node_background)])  # Absolute increase in energy at the event node, per band
        ratio_rows.append([event_node, *(node_event / node_background)])  # Ratio of energy at the event node, per band
        neighbors_ratio_rows.append([event_node, *(
                    neighbors_event - neighbors_background)])  # Absolute increase in energy at the event node and its neighbors, per band

    return (dev_rows, output_rows, rank_rows,top_rows,
         background_rows,
         event_rows,
         increase_rows, ratio_rows, neighbors_ratio_rows)


def select_pairs(G, config):
    # Extract node IDs
    center_nodes = config.atom_center_nodes  # shape (N,) list of node IDs from the atom centers

    # Calculate shortest-path distances (in hops)
    distances = shortest_path(  # shape (center_nodes, N) array of shortest path distances between all pairs of nodes in the graph
        G.W,
        directed=False,
        unweighted=True,
        indices=center_nodes
    )[:, center_nodes]  # Only keep distances between the center nodes

    # Identify eligible pairs (based on min and max hops distances)
    eligible_pairs = [
        (center_nodes[i], center_nodes[j])
        for i in range(len(center_nodes))
        for j in range(i + 1, len(center_nodes))
        if config.events.pair_hops_min <= distances[i, j] <= config.events.pair_hops_max
    ]

    # Select a number of pairs to use for the experiment
    num_pairs = len(config.atom_centers)

    # Reproducibility
    random.seed(config.events.pairs_seed)

    # Randomly select pairs without replacement
    selected_pairs = random.sample(
        eligible_pairs,
        k=min(num_pairs, len(eligible_pairs))
    )

    dropped_pairs = sorted(set(eligible_pairs) - set(selected_pairs))

    return eligible_pairs, selected_pairs, dropped_pairs, distances


def two_node_event(
        G,
        config,
        background_x,
        wavelet_filter,
        background_filtered_x,
        report
    ):
    def atom_at(node):
        delta_x = np.zeros(G.N)
        delta_x[node] = config.events.value  # Value from YAML file (it should be 1.0 for a unit spike)
        atom_output_x = wv_f.wv_filter(G, wavelet_filter, delta_x, asdict(config),
                                       report, silent=True)  # unit spike in x, as in step 2
        return atom_output_x

    # Build pairs of nodes from the atom centers
    eligible_pairs, selected_pairs, dropped_pairs, distances = select_pairs(G, config)
    center_nodes = config.atom_center_nodes  # shape (N,) list of node IDs from the atom centers

    dev_rows, identified_rows, rank_rows, output_rows, top_node_rows = [], [], [], [], []

    for node_u, node_v in selected_pairs:

        atom_u = atom_at(node_u)
        atom_v = atom_at(node_v)

        identified_band = []
        # center_node = center.node  # center_node is the node where the event will be added to the signal
        # print(f"\n=== Adding event at atom center: {center_node}")
        event_x = background_x.copy()  # we will use event_x as the background signal + events
        b_u = background_x[node_u]  # initial background signal value at the center node, before adding the event
        b_v = background_x[node_v]  # initial background signal value at the center node, before adding the event

        if config.events.value_type == "absolute":
            event_x[node_u] = config.events.value  # replace center node with the event value, which is absolute
            event_x[node_v] = config.events.value  # replace center node with the event value, which is absolute
        elif config.events.value_type == "relative":
            event_x[node_u] = b_u * (1 + config.events.value)
            event_x[node_v] = b_v * (1 + config.events.value)
        jump_u = event_x[node_u] - b_u  # jump from background to event value at the center node
        jump_v = event_x[node_v] - b_v  # jump from background to event value at the center node

        event_filtered_x = wv_f.wv_filter(G, wavelet_filter, event_x, asdict(config),
                                          report)  # event signal output shape (N, Nf)

        # due to filter linearity, the event_filtered_x = background_filtered_x + (jump * atom_output)
        # the difference between event_filtered_x and background_filtered_x should be equal to jump * atom_output
        # we want to confirm this is the case, so we compute the change in the filtered signal and compare it to jump * atom_output
        actual_change = event_filtered_x - background_filtered_x  # The change between the event signal and the background signal, per band
        predicted_change = jump_u * atom_u + jump_v * atom_v  # shape (N, Nf) The predicted change in the filtered signal due to the event, per band
        max_deviation = np.max(np.abs(actual_change - predicted_change), axis=0)  # shape (Nf,) expect round-off

        dev_rows.append([f"{node_u} - {node_v}", *max_deviation])

        hops_u = shortest_path(G.W, unweighted=True,
                               indices=node_u)  # shape (N,) array of shortest path distances from the center node to all other nodes in the graph
        hops_v = shortest_path(G.W, unweighted=True,
                               indices=node_v)  # shape (N,) array of shortest path distances from the center node to all other nodes in the graph

        output_row, rank_row, top_node_row = [f"{node_u} - {node_v}"], [f"{node_u} - {node_v}"], [
            f"{node_u} - {node_v}"]
        for band in range(config.wavelet.Nf):  # Evaluate bands ability to detect the event and its location
            atom_absolute_vals = np.abs(
                event_filtered_x[:, band])  # Absolute values of the event output signal for the band
            rank_u = 1 + np.count_nonzero(
                atom_absolute_vals > atom_absolute_vals[
                    node_u] + config.events.tie_tolerance)  # 1 = largest in the band
            rank_v = 1 + np.count_nonzero(
                atom_absolute_vals > atom_absolute_vals[
                    node_v] + config.events.tie_tolerance)  # 1 = largest in the band
            identified = max(rank_u, rank_v) <= 2  # shape (Nf,)  # True if either node is ranked 1 or 2 in the band
            identified_band.append("Yes" if identified else "No")

            output_row.append(
                f"{event_filtered_x[node_u, band]:.5f} - {event_filtered_x[node_v, band]:.5f}")
            rank_row.append(f"{rank_u} - {rank_v}")
            top_node = int(np.argmax(atom_absolute_vals))  # Node with Maximum value in the band

            top_dist_node_u = int(np.argmax(
                atom_absolute_vals[center_nodes]))  # Node with Maximum value in the band among the atom centers
            top_dist_node_v = int(np.argmax(atom_absolute_vals[center_nodes]))  # Node
            top_node_row.append("event node" if top_node in [node_u, node_v]
                                else f"{top_node} ({int(hops_u[top_node])} - {int(hops_v[top_node])} hops)")

        identified_rows.append(
            [f"{node_u} - {node_v}", f"{b_u:.4f} - {b_v:.4f}", f"{event_x[node_u]} - {event_x[node_v]}",
             f"{jump_u:.4f} - {jump_v:.4f}", *identified_band])
        output_rows.append(output_row)
        rank_rows.append(rank_row)
        top_node_rows.append(top_node_row)

    return (eligible_pairs, selected_pairs, dropped_pairs,
            center_nodes, distances,
            dev_rows,
            identified_rows,
            output_rows,
            rank_rows,
            top_node_rows)
