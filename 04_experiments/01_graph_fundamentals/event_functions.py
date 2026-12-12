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
        background_x,
        wavelet_filter,
        background_filtered_x,
        report
    ):
    rows, output_rows, rank_rows, top_rows = [], [], [], []
    increase_rows, ratio_rows, neighbors_ratio_rows = [], [], []
    background_rows, event_rows = [], []

    for center in config.atom_centers:
        center_node = center.node  # center_node is the node where the event will be added to the signal
        print(f"\n=== Adding event at atom center: {center_node}")
        event_x = background_x.copy()  # we will use event_x as the background signal + events
        b = background_x[center_node]  # initial background signal value at the center node, before adding the event
        if config.events.value_type == "absolute":
            event_x[center_node] = config.events.value  # replace center node with the event value, which is absolute
        elif config.events.value_type == "relative":
            event_x[center_node] = b * (1 + config.events.value)
        jump = event_x[center_node] - b  # jump from background to event value at the center node

        event_filtered_x = wv_f.wv_filter(G, wavelet_filter, event_x, asdict(config), report)  # event signal output
        change = event_filtered_x - background_filtered_x  # The change between the event signal and the background signal, per band

        # Compute the atom for the center node and compare with the change in the filtered signal
        delta_x = np.zeros(G.N);
        delta_x[center_node] = config.events.value  # Value from YAML file (it should be 1.0 for a unit spike)
        atom_output_x = wv_f.wv_filter(G, wavelet_filter, delta_x, asdict(config),
                                       report)  # unit spike in x, as in step 2
        max_dev = np.max(np.abs(change - jump * atom_output_x), axis=0)   # shape (Nf,) expect round-off
        # Print the summary for the atom center
        print(f"\n--Max deviation for atom center {center_node}:")
        print(f"\n  Max deviation per band: {[f'{x:.6g}' for x in max_dev]}")
        rows.append([center_node, b, event_x[center_node], jump, *max_dev])

        # Evaluate the filter output and whether the event is detected and where
        hops = shortest_path(G.W, unweighted=True,
                             indices=center_node)  # shape (N,) array of shortest path distances from the center node to all other nodes in the graph

        out_row, rank_row, top_row = [center_node], [center_node], [center_node]
        for band in range(config.wavelet.Nf):  # Evaluate bands ability to detect the event and its location
            atom_absolute_vals = np.abs(
                event_filtered_x[:, band])  # Absolute values of the event output signal for the band
            rank = 1 + np.count_nonzero(
                atom_absolute_vals > atom_absolute_vals[
                    center_node] + config.events.tie_tolerance)  # 1 = largest in the band

            top_node = int(np.argmax(atom_absolute_vals))  # Node with Maximum value in the band
            out_row.append(
                event_filtered_x[center_node, band])  # record the event output value at the center node for the band
            rank_row.append(rank)  # record the rank of the center node in the band
            top_row.append("event node" if top_node == center_node
                           else f"{top_node} ({int(hops[top_node])} hops)")
        output_rows.append(out_row)
        rank_rows.append(rank_row)
        top_rows.append(top_row)

        # collect bakground and event signal values at the event nodes
        background_rows.append([center_node, b, *background_filtered_x[center_node]])
        event_rows.append([center_node, event_x[center_node], *event_filtered_x[center_node]])

        # Evaluate energy of the event signal output at the event node for each band
        E_background = background_filtered_x ** 2  # Energy per node and band, no event (N, Nf)
        E_event = event_filtered_x ** 2  # Energy per node and band, with event

        node_background, node_event = E_background[center_node], E_event[
            center_node]  # Energy at the event node, per band
        neighbors = hops <= 1  # event node and its direct neighbors (1 hop away)
        neighbors_background, neighbors_event = np.sum(E_background[neighbors], axis=0), np.sum(E_event[neighbors],
                                                                                                axis=0)

        increase_rows.append(
            [center_node, *(node_event - node_background)])  # Absolute increase in energy at the event node, per band
        ratio_rows.append([center_node, *(node_event / node_background)])  # Ratio of energy at the event node, per band
        neighbors_ratio_rows.append([center_node, *(
                    neighbors_event - neighbors_background)])  # Absolute increase in energy at the event node and its neighbors, per band

    return (rows, output_rows, rank_rows,top_rows,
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