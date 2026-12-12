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

import general_functions as g_f
import signal_functions as s_f
import graph_functions as gr_f

#from io import StringIO
#from contextlib import redirect_stdout
from pygsp import graphs, filters, plotting, utils
from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout
from datetime import datetime
#from matplotlib.collections import PathCollection
#from scipy.sparse.csgraph import connected_components
#from scipy import sparse
#from sympy.printing.latex import other_symbols
from reporting import HTMLReport
#from scipy.sparse import csgraph
#from tabulate import tabulate


# ============================================================
# 2. FUNCTIONS
# ============================================================
def run_experiment(report):
    # 1. Generate a clean, readable timestamp
    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Print the entire parsed dictionary cleanly
    print(f"\n--- Experiment Run: {run_timestamp}")
    # print summary of steps
    print("--- Experiment Steps Summary ---")
    print("STEP 00 - Initialization")
    print("STEP 01 - Load Minnesota Graph and Compute Laplacian and Fourier Basis")
    print("STEP 02 - Create Input Signal")
    print("STEP 03 - Obtain Input Signal Energy Spectrum")
    print("STEP 04 - Smoothness Analysis after Reshuffling the Signal")

    print("\n============================================================")
    print("STEP 00 - Initialization")
    print("============================================================")

    # 2. Set display formatting
    g_f.setup_numpy_formatting()

    # 3. Load Configuration from YAML file into config dictionary and load values into separate dictionaries
    config = g_f.load_config("spectral_case_check_1_1_config.yaml")
    # Graph parameters
    graph_config = config["graph"]
    graph_name = config["graph"]["name"]
    normalized_graph = config["graph"]["normalized"]

    # Spectral parameters
    spectral_config = config["spectral"]

    # Wavelet parameters
    wavelet_config = config["wavelet"]
    wavelet_type = config["wavelet"]["type"]
    Nf = config["wavelet"]["Nf"]
    lpfactor = config["wavelet"]["lpfactor"]
    normalize = config["wavelet"]["normalize"]

    # Atom parameters
    atom_config = config["atom_config"]
    support_threshold = config["atom_config"]["support_threshold"]

    # Signal parameters
    signal_config = config["signal"]
    signal_type = config["signal"]["type"]
    random_seed = config["signal"]["random_seed"]
    smooth_signal = config["signal"]["smooth_signal"]
    upper_limit_random_signal = config["signal"]["upper_limit_random_signal"]

    # Atom centers
    atom_centers_config = config["atom_centers"]

    # ---------------------------------------------
    # STEP 01. Load Minnesota Graph and Compute Laplacian and Fourier Basis
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 01 - Load Minnesota Graph and Compute Laplacian and Fourier Basis")
    print("============================================================")
    G = gr_f.load_graph(config, report)

    """
    # ---------------------------------------------
    # STEP 02. Wavelet: Create Wavelet Filter Bank
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 02 - Wavelet: Create Wavelet Filter Bank")
    print("============================================================")

    wavelet_filter = create_wavelet_bank(G, wavelet_config, graph_config, eigenvalues, report)
    """

    # ---------------------------------------------
    # STEP 02. Random Signal: Create random signal and analyze its wavelet transform
    # ---------------------------------------------
    # since there will be corrections of the same signal, the following naming convention is used:
    # {variable}_x: variable in raw x units
    # {variable}_y: variable in y units (either input to filter or output from filter)
    print("\n============================================================")
    print(f"STEP 02 - Create Input Signal: {signal_type}")
    print("============================================================")

    if signal_type in ["constant", "background", "events"]:
        signal_x = s_f.create_signal(G, signal_type, smooth_signal, upper_limit_random_signal, random_seed, report)
    else:
        print("\n--No constant or smooth signal will be created.")


    # ---------------------------------------------
    # STEP 03. Obtain signal energy spectrum for the random signal
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 03 - Obtain Input Signal Energy Spectrum")
    print("============================================================")

    if signal_type in ["constant", "background", "events"]:
        signal_energy_spectrum = s_f.obtain_signal_energy_spectrum(G, signal_type, signal_x, report)


    # ---------------------------------------------
    # STEP 04. Smoothness Analysis after reshuffling the signal
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 04 - Smoothness Analysis after Reshuffling the Signal")
    print("============================================================")

    if signal_type in ["background", "events"]:
        smoothness = s_f.smoothness_analysis(G, signal_x, random_seed, report, num_reshuffles=1000)
    else:
        print("\n--No smoothness analysis will be performed for constant signal.")



    return

# ============================================================
# 3. MAIN EXECUTION
# ============================================================
def main():

    # ---------------------------------------------
    # STEP 00. Initialize Reporting
    # ---------------------------------------------

    report = HTMLReport(title="Spectral Case Experiment Check_1_1, Step_3: Signal and events")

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

