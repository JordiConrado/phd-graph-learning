"""Analyze a PyGSP wavelet filter bank and representative vertex-domain atoms.

This experiment is step 2 of the spectral case check. It loads
``spectral_case_config_step_1_2.yaml``, constructs the configured graph and Laplacian,
creates a Mexican-hat or other PyGSP wavelet filter bank, and evaluates:

* spectral filter responses and frame bounds;
* wavelet atoms centred at the configured graph nodes;
* effective support and graph-hop radius;
* radial decay profiles;
* zero-sum properties;
* neighborhood structure and twin-node behavior.

Run this file from ``04_experiments/01_graph_fundamentals`` so that the relative
YAML configuration and report paths resolve correctly. Matplotlib figures are
added to an HTML report named ``check_1_1_step_2_<timestamp>.html`` under
``04_experiments/01_graph_fundamentals/reports``.

Configuration
-------------
The script reads the following settings from ``spectral_case_config_step_1_2.yaml``:

* ``graph``: graph class and Laplacian type;
* ``spectral_analysis``: Laplacian and eigenvalue settings;
* ``wavelet_analysis``: wavelet class, filter count, low-pass factor, and
  normalization mode;
* ``atom_analysis.support_threshold``: relative magnitude threshold used to
  measure effective atom support;
* ``atom_centers``: graph nodes and metadata used as wavelet atom centers.

Outputs
-------
The script writes tabulated console diagnostics, displays Matplotlib figures,
mirrors console output to ``sys.stdout`` and an HTML report buffer, and saves
the completed HTML report. It requires a working PyGSP graph, SciPy, SymPy,
Matplotlib, YAML, and Tabulate installation.
"""


# ============================================================
# 1. IMPORTS
# ============================================================
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pygsp.utils
import yaml
import pprint
import reporting

import general_functions as g_f
import signal_functions as s_f
import graph_functions as gr_f
import wavelet_functions as wv_f

from io import StringIO
from contextlib import redirect_stdout
from pygsp import graphs, filters, plotting, utils
from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout
from datetime import datetime
from matplotlib.collections import PathCollection
from scipy.sparse.csgraph import connected_components
from sympy.printing.latex import other_symbols
from reporting import HTMLReport
from scipy.sparse import csgraph
from tabulate import tabulate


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
    print("STEP 02 - Wavelet: Create Wavelet Filter Bank")
    print("STEP 03 - Wavelet Analysis: Wavelet frames and frames bounds")
    print("STEP 04 - Atom Analysis: Visualize Wavelet Atoms in the Vertex Domain")
    print("STEP 05 - Atom Analysis: Calculate Effective Support and Hop Radius")
    print("STEP 06 - Atom Analysis: Radial Profiles")
    print("STEP 07 - Atom Analysis: Zero-Sum Check")
    print("STEP 08 - Neighborhood Analysis: Neighbor Details for Each Atom Center")
    print("STEP 09 - Twin nodes Analysis: Identity Check")
    print("============================================================")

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


    # ---------------------------------------------
    # STEP 02. Wavelet: Create Wavelet Filter Bank
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 02 - Wavelet: Create Wavelet Filter Bank")
    print("============================================================")

    wavelet_filter = wv_f.wv_create(G, config, report)


    # ---------------------------------------------
    # STEP 03. Wavelet Analysis: Wavelet frames and frames bounds
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 03 - Wavelet Analysis: Wavelet Frames and Frame Bounds")
    print("Hammond Theorem 5.6: If the wavelet filter bank is complete, "
          "then it should form a frame, and we can compute the frame bounds A and B.")
    print("============================================================")

    wv_f.wv_analysis(G, wavelet_filter, config, report)


    # ---------------------------------------------
    # STEP 04. Atom analysis: visualize the wavelet atoms in the vertex domain
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 04 - Atom Analysis: Visualize Wavelet Atoms in the Vertex Domain")
    print("============================================================")

    wv_f.wv_atom_analysis(G, wavelet_filter, config, report)


    # ---------------------------------------------
    # STEP 05. Atom analysis: Calculate the effective support for each atom and compare with the theoretical support
    # A node is inside the support of an atom if its absolute value is greater than a small threshold (0.1)
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 05 - Atom Analysis: Calculate Effective Support and Hop Radius")
    print("Effective support: nodes where |atom| > SUPPORT_THRESHOLD · max|atom| (SUPPORT_THRESHOLD = 0.1). ")
    print("This is a relative threshold, not the support in the strict sense (non-zero entries): ")
    print("the atoms are not compactly supported. Compact support means non-zero nodes are within a bounded neighborhood of the center node. ")
    print("Hop radius: the largest hop distance ")
    print("from the center within the effective support.")
    print("============================================================")

    # At this point, we have the atoms for both the Twin Cities and Northeast nodes.
    # the atoms have been corrected.

    wv_f.wv_atom_support_and_radius(G, wavelet_filter, config, report)


    # ---------------------------------------------
    # STEP 06. Atom Analysis: Radial profile of each atom
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 06 - Atom Analysis: Radial Profiles")
    print("Normalized (against max |atom_value|) atom values against hop distance from the center node")
    print("============================================================")

    wv_f.wv_atom_radial_profiles(G, wavelet_filter, config, report)


    # ---------------------------------------------
    # STEP 07. Atom Analysis: Degrees and zero-sum check
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 07 - Atom Analysis: Zero-Sum Check")
    print("Zero-sum check (normalized Laplacian, unit spike in x): ")
    print(" Σₖdₖ·atom-xₖ = Σₖ √dₖ·atom-yₖ = g(0)·dₙ for each atom")
    print(" With combinatorial laplacian, the zero-sum check is Σₖatomₖ = g(0)")
    print("============================================================")

    # perform zero-sum check
    # Σₖ dₖ·atomₖ for each filter
    # print(f"\n--Zero-sum check for each atom:")

    wv_f.wv_atom_zero_sum_property(G, wavelet_filter, config, report)


    # ---------------------------------------------
    # STEP 08. Neighborhood Analysis: Neitghborhood details for each atom center
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 08 - Neighborhood Analysis: Neighbor Details for Each Atom Center")
    print("============================================================")

    wv_f.wv_atom_neighborhood_analysis(G, wavelet_filter, config, report)


    # ---------------------------------------------
    # STEP 09. Twin nodes analysis: Identity Check
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 09 - Twin nodes Analysis: Identity Check")
    print("============================================================")

    wv_f.wv_atom_identity_check(G, wavelet_filter, config, report)


    return

# ============================================================
# 3. MAIN EXECUTION
# ============================================================
def main():
    """Run the wavelet-bank and atom analyses for the configured graph.

    The function is initialized from module-level ``cfg`` and ``p_*`` variables
    populated in ``if __name__ == "__main__"``. It constructs the graph and
    Laplacian, creates the selected filter bank, adds plots to the module-level
    ``report``, and prints the intermediate and final diagnostics.
    """

    # ---------------------------------------------
    # STEP 00. Initialize Reporting
    # ---------------------------------------------

    report = HTMLReport(title="Spectral Case Experiment Check_1_1, Step_2: Wavelet Bank and Atom Analysis")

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

