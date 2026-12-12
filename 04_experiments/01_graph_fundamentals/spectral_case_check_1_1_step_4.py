# ============================================================
# 1. IMPORTS
# ============================================================
import sys
import numpy as np
#import matplotlib
import matplotlib.pyplot as plt
#import pygsp.utils
#import yaml
#import pprint
#import reporting
import typing
import random

#from io import StringIO
#from contextlib import redirect_stdout
from pygsp import graphs, filters, plotting, utils
from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout
from datetime import datetime
#from matplotlib.collections import PathCollection
from scipy.sparse.csgraph import connected_components, shortest_path
#from scipy import sparse
#from sympy.printing.latex import other_symbols
from reporting import HTMLReport
#from scipy.sparse import csgraph
#from tabulate import tabulate
from tabulate import tabulate
from dataclasses import dataclass, asdict, fields, is_dataclass
from itertools import combinations


import general_functions as g_f
import signal_functions as sig_f
import graph_functions as gr_f
import wavelet_functions as wv_f
import event_functions as ev_f
import config_functions as cfg_f


# ============================================================
# 2. FUNCTIONS
# ============================================================
def run_experiment(report):

    # 1. Generate a clean, readable timestamp
    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Print the entire parsed dictionary cleanly
    print(f"\n--- Experiment Run: {run_timestamp}")
    # print summary of steps
    step_count = 0
    print("--- Experiment Steps Summary ---")
    print(f"STEP {step_count:02d} - Initialization")
    step_count += 1
    print(f"STEP {step_count:02d} - Load Minnesota Graph and Compute Laplacian and Fourier Basis")
    step_count += 1
    print(f"STEP {step_count:02d} - Create Input Signal")
    step_count += 1
    print(f"STEP {step_count:02d} - Add Event to the Signal")
    step_count += 1
    print(f"STEP {step_count:02d} - Obtain Input Signal Energy Spectrum")
    step_count += 1
    print(f"STEP {step_count:02d} - Smoothness Analysis after Reshuffling the Signal")
    step_count += 1
    print(f"STEP {step_count:02d} - Create the Wavelet Bank")
    step_count += 1
    print(f"STEP {step_count:02d} - Filter Signal with Wavelet Bank")

    step_count = 0
    print("\n============================================================")
    print(f"STEP {step_count:02d} - Initialization")
    print("============================================================")
    step_count += 1

    # 2. Set display formatting
    g_f.setup_numpy_formatting()


    # 3. Load Configuration from YAML file into config dictionary and load values into separate dictionaries
    config = cfg_f.load_config("spectral_case_check_1_1_config.yaml")

    # ---------------------------------------------
    # Load Minnesota Graph and Compute Laplacian and Fourier Basis
    # ---------------------------------------------
    print("\n============================================================")
    print(f"STEP {step_count:02d} - Load Minnesota Graph and Compute Laplacian and Fourier Basis")
    print("============================================================")
    step_count += 1

    G = gr_f.load_graph(asdict(config), report)

    # ---------------------------------------------
    # Random Signal: Create random signal and analyze its wavelet transform
    # ---------------------------------------------
    # since there will be corrections of the same signal, the following naming convention is used:
    # {variable}_x: variable in raw x units
    # {variable}_y: variable in y units (either input to filter or output from filter)
    print("\n============================================================")
    print(f"STEP {step_count:02d} - Create Input Signal: {config.signal.type}")
    print("============================================================")
    step_count += 1
    signal_type = config.signal.type
    smooth_signal = config.signal.smooth_signal
    upper_limit_random_signal = config.signal.upper_limit_random_signal
    random_seed = config.signal.random_seed

    if signal_type in ["constant", "background", "events"]:
        signal_x = sig_f.create_signal(G, signal_type, smooth_signal, upper_limit_random_signal, random_seed, report)
    else:
        print("\n--No constant or smooth signal will be created.")


    # ---------------------------------------------
    # Obtain signal energy spectrum for the random signal
    # ---------------------------------------------
    print("\n============================================================")
    print(f"STEP {step_count:02d} - Obtain Input Signal Energy Spectrum")
    print("============================================================")
    step_count += 1
    signal_type = config.signal.type

    if signal_type in ["constant", "background", "events"]:
        signal_energy_spectrum = sig_f.obtain_signal_energy_spectrum(G, signal_type, signal_x, report)


    # ---------------------------------------------
    # <Smoothness Analysis after reshuffling the signal
    # ---------------------------------------------
    print("\n============================================================")
    print(f"STEP {step_count:02d} - Smoothness Analysis after Reshuffling the Signal")
    print("============================================================")
    step_count += 1
    random_seed = config.signal.random_seed

    if signal_type in ["background", "events"]:
        smoothness = sig_f.smoothness_analysis(G, signal_x, random_seed, report, num_reshuffles=1000)
    else:
        print("\n--No smoothness analysis will be performed for constant signal.")


    # ---------------------------------------------
    # Create the wavelet bank
    # ---------------------------------------------
    print("\n============================================================")
    print(f"STEP {step_count:02d} - Create the Wavelet Bank")
    print("============================================================")
    step_count += 1

    wavelet_filter = wv_f.wv_create(G, asdict(config), report)


    # ---------------------------------------------
    # Filter signal with wavelet bank and analyze the results
    # ---------------------------------------------
    print("\n============================================================")
    print(f"STEP {step_count:02d} - Filter Signal with Wavelet Bank")
    print("============================================================")
    step_count += 1

    filtered_x = wv_f.wv_filter(G, wavelet_filter, signal_x, asdict(config), report)       # ×√d, bank, ÷√d  -> (N, Nf)

    # ---------------------------------------------
    # Add event to the signal and filter the signal with wavelet bank
    # ---------------------------------------------
    print("\n============================================================")
    print(f"STEP {step_count:02d} - Add Event(s) to the Signal and Filter the Signal with Wavelet Bank")
    print("============================================================")
    step_count += 1

    # Prepare the background signal and filtered background signal for event analysis
    background_x = signal_x.copy()  # final background, never modified
    background_filtered_x = filtered_x.copy()  # ×√d, bank, ÷√d  -> (N, Nf)
    event_type = config.events.type

    if event_type == "single_node":

        # Compute the event signal and filtered output for each atom center
        (rows, output_rows, rank_rows,top_rows,
         background_rows,
         event_rows,
         increase_rows, ratio_rows, neighbors_ratio_rows,
         ) = ev_f.single_node_event(
            G,
            config,
            background_x,
            wavelet_filter,
            background_filtered_x,
            report)

        # Printing preparation for the summary tables
        bands = ["Low-pass"] + [f"W{j}" for j in range(1, config.wavelet.Nf)]
        headers = ["Event node", "Original Signal Value", "Event Value", "Jump"] + \
                  [f"Max Deviation {b}" for b in bands]
        col_alignment = ("right", "right", "right", "right") + ("right",) * config.wavelet.Nf
        float_format = ("", ".4f", ".2f", ".4f") + (".2e",) * config.wavelet.Nf

        # Print summary of the single node events
        print(f"\n--Summary of single node events:")
        print(f"\n--Check - Max over all nodes of |change − jump·atom| per band (expect round-off), (change=event_filtered_x − background_filtered_x):")
        print(tabulate(rows, headers=headers, tablefmt="github", floatfmt=float_format))
        print(f"\n--Event signal output at the event location by band:")
        print(tabulate(output_rows, headers=["Event node"] + bands, tablefmt="github", floatfmt=".5f"))
        print(f"\n--Rank of the event node in the output signal by band:")
        print(tabulate(rank_rows, headers=["Event node"] + bands, tablefmt="github"))
        print(f"\n--Top node in the output signal by band:")
        print(tabulate(top_rows, headers=["Event node"] + bands, tablefmt="github"))

        # Event and background singal values at the event nodes, and filtered output by band
        print("\n--Background (no event) at the event node: signal value and filtered output by band:")
        print(tabulate(background_rows, headers=["Event node", "Signal x"] + bands,
                       tablefmt="github", floatfmt=".5e"))

        print("\n--With event at the event node: signal value and filtered output by band:")
        print(tabulate(event_rows, headers=["Event node", "Signal x"] + bands,
                       tablefmt="github", floatfmt=".5f"))

        # Energy levels
        print(f"\n--Energy increase at the event node by band:")
        print(tabulate(increase_rows, headers=["Event node"] + bands, tablefmt="github", floatfmt=".5e"))
        print(f"\n--Energy ratio at the event node by band:")
        print(tabulate(ratio_rows, headers=["Event node"] + bands, tablefmt="github", floatfmt=".5e"))
        print(f"\n--Energy increase at the event node and its neighbors by band:")
        print(tabulate(neighbors_ratio_rows, headers=["Event node"] + bands, tablefmt="github", floatfmt=".5e"))

    elif event_type == "two_node":

        # Build pairs of nodes from the atom centers
        eligible_pairs, selected_pairs, dropped_pairs, distances = ev_f.select_pairs(G, config)
        center_nodes = config.atom_center_nodes  # shape (N,) list of node IDs from the atom centers

        bands = ["Low-pass"] + [f"W{j}" for j in range(1, config.wavelet.Nf)]
        headers = ["Event Pair", "Original Signal Value", "Event Value", "Jump"] + \
                  [f"{b}" for b in bands]
        col_alignment = ("left", "left", "left", "right") + ("right",) * config.wavelet.Nf
        float_format = ("", ".4f", "", ".4f") + ("",) * config.wavelet.Nf
        identified_rows, rank_rows, output_rows, top_node_rows = [], [], [], []

        for node_u, node_v in selected_pairs:
            identified_band = []
            #center_node = center.node  # center_node is the node where the event will be added to the signal
            #print(f"\n=== Adding event at atom center: {center_node}")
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

            event_filtered_x = wv_f.wv_filter(G, wavelet_filter, event_x, asdict(config), report)  # event signal output
            change = event_filtered_x - background_filtered_x  # The change between the event signal and the background signal, per band

            hops_u = shortest_path(G.W, unweighted=True,
                                 indices=node_u)  # shape (N,) array of shortest path distances from the center node to all other nodes in the graph
            hops_v = shortest_path(G.W, unweighted=True,
                                 indices=node_v)  # shape (N,) array of shortest path distances from the center node to all other nodes in the graph

            output_row, rank_row, top_node_row = [f"{node_u} - {node_v}"], [f"{node_u} - {node_v}"], [f"{node_u} - {node_v}"]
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

                top_dist_node_u = int(np.argmax(atom_absolute_vals[center_nodes]))  # Node with Maximum value in the band among the atom centers
                top_dist_node_v = int(np.argmax(atom_absolute_vals[center_nodes]))  # Node
                top_node_row.append("event node" if top_node in [node_u, node_v]
                               else f"{top_node} ({int(hops_u[top_node])} - {int(hops_v[top_node])} hops)")

            identified_rows.append([f"{node_u} - {node_v}", f"{b_u:.4f} - {b_v:.4f}", f"{event_x[node_u]} - {event_x[node_v]}",
                         f"{jump_u:.4f} - {jump_v:.4f}", *identified_band])
            output_rows.append(output_row)
            rank_rows.append(rank_row)
            top_node_rows.append(top_node_row)

        print(f"\n--Summary of two node events:")
        print(f"\nEligible pairs: {len(eligible_pairs)}, selected: {len(selected_pairs)}")
        for u, v in selected_pairs:
            i, j = center_nodes.index(u), center_nodes.index(v)
            print(f"Node {u}({G.d[i]}) - Node {v}({G.d[j]}): {int(distances[i, j])} hops")

        print(f"Not selected: {dropped_pairs}")

        print("\n--Identified pairs of nodes with event by band (Yes/No):")
        print(tabulate(identified_rows, headers=headers, tablefmt="github", floatfmt=float_format))
        print("\n--Output values for each pair of nodes with event by band:")
        print(tabulate(output_rows, headers=["Event pair"] + bands, tablefmt="github", floatfmt=float_format))
        print("\n--Rank of the event nodes for each pair of nodes with event by band:")
        print(tabulate(rank_rows, headers=["Event pair"] + bands, tablefmt="github", floatfmt=float_format))
        print("\n--Top event nodes for each pair of nodes with event by band:")
        print(tabulate(top_node_rows, headers=["Event pair"] + bands, tablefmt="github", floatfmt=float_format))


    return

# ============================================================
# 3. MAIN EXECUTION
# ============================================================
def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    main_title = "Spectral Case Experiment Check_1_1, Step_4: Filtering"
    report_file = f"spectral_case_check_1_1_step_4_{timestamp}.html"

    # ---------------------------------------------
    # STEP 00. Initialize Reporting
    # ---------------------------------------------

    report = HTMLReport(title=main_title)

    console_output = StringIO()


    # ---------------------------------------------
    # STEP 01. Execute the experiment and capture console output
    # ---------------------------------------------

    with redirect_stdout(g_f.Tee(sys.stdout, console_output)):
        run_experiment(report)


    # ---------------------------------------------
    # STEP 02. Finalize Reporting
    # ---------------------------------------------

    report.set_console_output(console_output.getvalue())

    # Generate report
    report_dir = Path(__file__).parent / "reports"
    script_name = Path(__file__).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"{script_name}_{timestamp}.html"
    report.save(report_path)
    print(f"\n\n--REPORT GENERATED: {report_path}")

# ============================================================
# 4. ENTRY POINT
# ============================================================
if __name__ == "__main__":
    main()




