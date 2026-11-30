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

import my_tools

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
# 2. CONFIGURATION
# ============================================================

def load_config(config_path="spectral_case_config_step_3.yaml"):

    # 1. Load YAML configuration
    with open(config_path, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    # 2. Extract configuration parameters
    config = {

        # Graph initialization
        "graph": {
            "name": cfg["graph"]["name"],
            "normalized": cfg["graph"]["normalized"],
        },

        # Spectral analysis
        "spectral": {
            "tolerance": float(cfg["spectral"]["tolerance"]),
            "residual": float(cfg["spectral"]["residual"]),
            "pct_saturation": cfg["spectral"]["pct_saturation"],
            "analyze_spectrum_symmetry": cfg["spectral"]["analyze_spectrum_symmetry"],
            "meaningful_magnitude_threshold": float(
                cfg["spectral"]["meaningful_magnitude_threshold"]
            ),
            "analyze_lambda_1_multiplicity": cfg["spectral"]["analyze_lambda_1_multiplicity"],
            "multiplicity_tolerance": float(
                cfg["spectral"]["multiplicity_tolerance"]
            ),
            "analyze_degree_distribution": cfg["spectral"]["analyze_degree_distribution"],
        },

        # Wavelet filter bank
        "wavelet": {
            "type": cfg["wavelet"]["type"],
            "Nf": cfg["wavelet"]["Nf"],
            "lpfactor": cfg["wavelet"]["lpfactor"],
            "normalize": cfg["wavelet"]["normalize"],
        },

        # Atom analysis
        "atom_config": {
            "support_threshold": float(
                cfg["atom_config"]["support_threshold"]
            ),
        },

        # Random signal generation
        "signal": {
            "type": cfg["signal"]["type"],
            "random_seed": cfg["signal"]["random_seed"],
            "smooth_signal": cfg["signal"]["smooth_signal"],
            "upper_limit_random_signal": float(
                cfg["signal"]["upper_limit_random_signal"]
            ),
        },

        # Atom centers
        "atom_centers": cfg["atom_centers"],
    }

    print("---Spectral Case Experiment Configuration:")

    print(yaml.dump(
        config,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True
    ))

    return config


# ============================================================
# 3. FUNCTIONS
# ============================================================

def load_graph(graph_config, report):
    # graph_class will contain the name of the graph from the configuration file, e.g., "Minnesota"
    graph_class = getattr(graphs, graph_config["name"])
    # Create an intermediate graph where weights are boolean, and convert to float
    G_orig = graph_class(connected=True)
    W_float = G_orig.W.astype(float)

    # Create graph with float weights
    G = graphs.Graph(W_float, coords=G_orig.coords)

    # normalize the Laplacian matrix and computer the Fourier basis
    laplacian_type = 'normalized'  if graph_config["normalized"] else 'combinatorial'
    G.compute_laplacian(lap_type=laplacian_type)
    G.compute_fourier_basis()

    eigenvalues = G.e
    eigenvectors = G.U

    return G


def create_wavelet_bank(G, wavelet_config, graph_config, report):
    if wavelet_config["type"] == "MexicanHat":
        print("\n--Mexican hat Wavelet Filter Bank — Spectral Kernels")
        print("--Low-pass kernel:")
        print("  h(λ)=(1.2/e)·exp(-(λ/(0.4·l_min))^4)")
        print("  where l_min = λ_max / lpfactor")
        print("  h(0) = 1.2 / e = {:.6f}".format(1.2 / np.e))

        print("--Band-pass kernels:")
        print("  g_j(λ) is wavelet j, using scale scale_j")
        if graph_config["normalized"]:
            print("  g_j(λ) = sqrt(scale_j) * (scale_j * λ) * exp(-scale_j * λ)")
        else:
            print("  g_j(λ) = (scale_j * λ) * exp(-scale_j * λ)")

        print("  j = 1, ..., {}".format(wavelet_config["Nf"] - 1))
        print("  g_j(0) = 0")
        print("  g_j(1) = scale_j * exp(-scale_j)"
              if not graph_config["normalized"] else
              "  g_j(1) = scale_j^(3/2) * exp(-scale_j)")

        print("--Configurationg parameters:")
        print(f"  Wavelet type: {wavelet_config['type']}")
        print(f"  Number of filters (Nf): {wavelet_config['Nf']}")
        print(f"  Low-pass factor (lpfactor): {wavelet_config['lpfactor']}")
        print(f"  Normalize: {wavelet_config['normalize']}")

        print(f"\n  {wavelet_config['type']} Wavelet filter bank created")

    print("\n--Wavelet eigenvalues:")
    # lmax and lmin are used to compute the scales of the wavelet filter bank.
    # lmax is the maximum eigenvalue of the graph Laplacian, and lmin is a design parameter (lmax / lpfactor).
    # both are used internally to compute the scales of the wavelet filter bank.
    # Obtain lmax which is the maximum eigenvalue of the graph Laplacian in the wavelet filter bank design
    lmax = np.max(G.e)
    lmin = lmax / wavelet_config["lpfactor"]
    print(f"  Maximum eigenvalue used in the Wavelet filter bank: {my_tools.smart_float_format(lmax)}")
    print(f"  Minimum eigenvalue used in the Wavelet filter bank: {my_tools.smart_float_format(lmin)}")
    print(f"\n  Compare G.lmax with the maximum eigenvalue of the graph:")
    print("  G.lmax:", my_tools.smart_float_format(G.lmax), "| max eigenvalue:", my_tools.smart_float_format(lmax), "| equal:", np.isclose(G.lmax, lmax))

    wavelet_class = getattr(filters, wavelet_config["type"])
    wavelet_filter = wavelet_class(G, Nf=wavelet_config["Nf"], lpfactor=wavelet_config["lpfactor"], normalize=wavelet_config["normalize"])

    # Plot frequency response of the wavelet filter bank (unchanged)
    fig, ax = plt.subplots(figsize=(10, 5))
    _ = wavelet_filter.plot(title='Filter bank of Mexican Hat wavelets', ax=ax)

    for line in ax.get_lines():
        if line.get_linestyle() != 'None':
            line.set_linewidth(0.5)
        else:
            line.set_markersize(1.0)
            line.set_alpha(0.1)

    # include legends
    legend = ax.get_legend()

    if legend:
        # Create new labels for the legend, including the low-pass filter and the wavelet filters with their scales
        new_labels = ["Low-pass (s = -)"]  # Filter 0 is low-pass filter

        # Add the description with the scale for each of the pure wavelets
        for i, scale in enumerate(wavelet_filter.scales):
            new_labels.append(f"Wavelet {i + 1} (s = {my_tools.smart_float_format(scale)})")

        # Set the new labels to the legend
        for text, new_label in zip(legend.get_texts(), new_labels):
            text.set_text(new_label)
            text.set_fontsize(8)

    report.add_figure(plt.gcf(),"Step 7 -- Filter bank of Mexican Hat wavelets")
    plt.show()

    # Recompute the scales independently and compare with the filter's own
    Nscales = wavelet_config["Nf"] - 1
    scales = utils.compute_log_scales(lmin, lmax, Nscales)
    print("\n--Wavelet scales:")
    print("  Recomputed scales:", scales)
    print("  Filter scales:    ", wavelet_filter.scales)
    print("  Scales match:", np.allclose(scales, wavelet_filter.scales))

    # Evaluate all filters with the public method: one row per filter
    # 20,001 points: lambda step about 1e-4, enough for 4-decimal peaks
    lambda_grid = np.linspace(0, G.lmax, 20001)
    responses = np.asarray(wavelet_filter.evaluate(lambda_grid)).reshape(wavelet_filter.n_filters, -1)

    # find index for lamb = 1 in the grid
    lamb_1_idx = np.argmin(np.abs(lambda_grid - 1))

    # Print wavelet summary
    print("\n--Wavelet Bank Summary:")
    headers = ["Band", "Scale (s)", "Lambda at Peak", "Value at Peak", "Value at λ=1", "Edge?"]
    col_alignment = ("left", "right", "right", "right", "right", "left")
    rows = []

    for idx in range(wavelet_filter.n_filters):
        response = responses[idx]
        peak_idx = np.argmax(response)
        peak_lambda = lambda_grid[peak_idx]
        peak_value = response[peak_idx]
        # flag peaks on the grid edges: the true peak could lie outside [0, lmax]
        at_edge = peak_idx in (0, len(lambda_grid) - 1)

        # get filter response for each filter at lambda = 1
        response_at_1 = response[lamb_1_idx]

        if idx == 0:
            name, scale_str = "Low-pass", "-"
        else:
            name, scale_str = f"Wavelet {idx}", f"{my_tools.smart_float_format(wavelet_filter.scales[idx - 1])}"
        rows.append([name, scale_str, peak_lambda, peak_value, response_at_1, ('yes' if at_edge else 'no')])

    print(tabulate(rows, headers=headers, tablefmt="github", colalign=col_alignment))

    return wavelet_filter


def create_signal(G, signal_type, smooth_signal, upper_limit_random_signal,random_seed, report):

    print(f"\n--Creating an input signal of type '{signal_type}' on the graph with {G.N} nodes:")
    if signal_type != "constant" and smooth_signal:
        print(f"  Random signal will {('be smoothed with Heat filter' if signal_type == 'smooth' else 'not be smoothed')}")

    # 1. Create a random signal on the graph, smooth the signal with a filter and
    # rescale it to the interval [0, 0.3] for visualization purposes

    np.random.seed(random_seed)  # For reproducibility
    if signal_type == "constant":
        input_x = np.full(G.N, upper_limit_random_signal)
    elif signal_type in ["background", "events"]:
        # Generate a random signal on the graph with values between 0 and 0.3
        input_x = np.random.rand(G.N) * upper_limit_random_signal

    # Compute x-signal total energy in the vertex domain
    spatial_energy_input_x = np.sum(np.abs(input_x)**2)

    # Print raw x-signal metrics
    my_tools.print_signal_metrics(G, input_x, "Raw input x-signal", spatial_energy_input_x, print_node_values=True)

    # 2. Apply correction to the random signal by multiplying it by the square root of the degree of each node
    input_y = input_x.copy()
    input_y *= np.sqrt(G.dw)
    # Compute y-signal total energy in the vertex domain
    spatial_energy_input_y = np.sum(np.abs(input_y) ** 2)
    # Print y-signal metrics
    my_tools.print_signal_metrics(G, input_y, "Degree-corrected input y-signal (y = D^{1/2}x)", spatial_energy_input_y, print_node_values=True)

    # If signal is constant, we will not smooth it
    if signal_type == "constant":
        return  input_x

    # 3. Apply a low-pass filter to smooth the y-signal
    print("\n--Applying a low-pass filter to smooth y-signal:")
    # Apply a low-pass filter to smooth the y- signal
    # PyGSP Heat filter is defined as exp(−scale·λ/λ_max) capped at 1
    low_pass_filter = filters.Heat(G, scale=20)  # scale is a smoothing parameter
    smooth_y = low_pass_filter.filter(input_y, method='exact')
    spatial_energy_smooth_y = np.sum(np.abs(smooth_y) ** 2)
    # Print uncorrected output signal metrics
    my_tools.print_signal_metrics(G, smooth_y, "Output smoothed y-signal ( h(L_n)y )", spatial_energy_smooth_y, print_node_values=True)
    smooth_x = smooth_y.copy()
    smooth_x /= np.sqrt(G.dw)
    spatial_energy_smooth_x = np.sum(np.abs(smooth_x) ** 2)
    # Print corrected output signal metrics
    my_tools.print_signal_metrics(G, smooth_x, "Output smoothed x-signal ( D^{-1/2}h(L_n)y )", spatial_energy_smooth_x, print_node_values=True)

    # 4.1 Twin nodes comparison of node values after smoothing and correction
    print("\n--Twin nodes comparison of node values after smoothing and correction:")
    print(f"  Raw input x-signal (node 96): {input_x[96]}")
    print(f"  Raw input x-signal (node 115): {input_x[115]}")
    print(f"  Raw input x-signal difference (node 96 - node 115): {input_x[96] - input_x[115]}")
    print(f"  Smoothed x-signal (node 96): {smooth_x[96]}")
    print(f"  Smoothed x-signal (node 115): {smooth_x[115]}")
    print(f"  Smoothed x-signal difference (node 96 - node 115): {smooth_x[96] - smooth_x[115]}")
    left_side = smooth_x[96] - smooth_x[115]
    h_at_1 = low_pass_filter.evaluate(1).item()
    right_side = (h_at_1 * (input_x[96] - input_x[115]))
    print(f"  Verification - Left side (smoothed x-signal): {left_side}")
    print(f"  Verification - Right side (raw x-signal): {right_side}")
    print(f"  Left side - Right side = {left_side - right_side}")

    # 5. Rescaling signal back to interval [0, 0.3]
    print(f"\n--Rescaling output x-signal using min-max normalization:")
    print(f"  using formula: f = 0.3 * (f - min(f)) / (max(f) - min(f))")

    rescale_min = np.min(smooth_x)
    rescale_max = np.max(smooth_x)
    print(f"  min(f) = {my_tools.smart_float_format(rescale_min)}")
    print(f"  max(f) = {my_tools.smart_float_format(rescale_max)}")

    rescaled_smooth_x = (
            0.3 * (smooth_x - rescale_min) / (rescale_max - rescale_min)
    )

    spatial_energy_rescaled_smooth_x = np.sum(np.abs(rescaled_smooth_x) ** 2)

    # Print rescaled corrected output signal metrics
    my_tools.print_signal_metrics(G, rescaled_smooth_x, "Rescaled output x-signal using min-max", spatial_energy_rescaled_smooth_x,
                         print_node_values=True)
    # Twin nodes comparison
    print("\n--Twin nodes comparison of node values after rescaling:")
    print(f"  Raw value x-signal (node 96): {input_x[96]}")
    print(f"  Raw value x-signal (node 115): {input_x[115]}")
    print(f"  Raw input x-signal difference (node 96 - node 115): {input_x[96] - input_x[115]}")
    print(f"  Rescaled x-signal (node 96): {rescaled_smooth_x[96]}")
    print(f"  Rescaled x-signal (node 115): {rescaled_smooth_x[115]}")
    print(f"  Rescaled x-signal difference (node 96 - node 115): {rescaled_smooth_x[96] - rescaled_smooth_x[115]}")

    # Unitary check for twin nodes 96 and 115 using the low-pass filter ψᵤ − ψᵥ = rescale·g(1)·(δᵤ − δᵥ))
    left_side = rescaled_smooth_x[96] - rescaled_smooth_x[115]
    h_at_1 = low_pass_filter.evaluate(1).item()
    rescaling_a = 0.3 / (rescale_max - rescale_min)
    right_side = (h_at_1 * rescaling_a * (input_x[96] - input_x[115]))
    print(f"  Filter value at frequency 1: {h_at_1}")
    print(f"  Rescaling factor: {rescaling_a}")
    print(f"  Verification - Left side (rescaled): {left_side}")
    print(f"  Verification - Right side (raw): {right_side}")
    print(f"  left side - right side = {left_side - right_side}")

    return rescaled_smooth_x


def obtain_signal_energy_spectrum(G, signal_type, input_x, report):

    # Apply input signal correction
    input_y = input_x.copy()
    input_y *= np.sqrt(G.dw)

    # Compute the Fourier transform of the input signal using PyGSP
    input_y_hat = G.U.T @ input_y

    # Compute the energy spectrum of the input signal
    energy_spectrum = np.abs(input_y_hat) ** 2

    # Add Parseval's theorem check: total energy in the vertex domain should equal total energy in the spectral domain
    E = energy_spectrum
    eigenvalues = G.e
    lam = eigenvalues

    total = E.sum()
    vertex_domain_energy = np.sum(G.dw*input_x**2)

    print(f"--Parseval's theorem check:")
    print(f"  Total vertex energy Σd·x²: {vertex_domain_energy:.5f}")
    print(f"  Total spectral energy Σŷ²: {total:.5f}")
    print(f"  Parseval check Σ d·x² − Σŷ²: {vertex_domain_energy - total:.3e}")
    print(f"  Fraction at λ = 0: {E[0] / total:.5f}")
    print(f"  Energy at λ > 0: {E[1:].sum():.5e}")
    print(f"  Rayleigh quotient Σλŷ²/Σŷ² (= xᵀLx/xᵀDx): {np.sum(lam * E) / total:.5e}")

    # Plot the energy spectrum and cumulative energy percentage
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.semilogy(
        eigenvalues,
        energy_spectrum,
        marker='o',
        markersize=2,
        linestyle='',
        label='Energy spectrum'
    )

    ax2 = ax.twinx()

    cumulative_energy_pct = np.cumsum(energy_spectrum) / np.sum(energy_spectrum) * 100

    ax2.plot(
        eigenvalues,
        cumulative_energy_pct,
        marker='_',
        color='red',
        linestyle='-',
        markersize=2,
        label='Cumulative energy'
    )

    # Labels and title
    ax.set_title(f"Energy Spectrum of the Input Signal (signal type = {signal_type})")
    ax.set_xlabel(r"Eigenvalue $\lambda$")
    ax.set_ylabel(r"Energy Spectrum ($|\hat{y}|^2$)")
    ax2.set_ylabel("Cumulative Energy (%)")
    ax2.set_ylim(0, 101)

    # Combined legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax.legend(lines1 + lines2, labels1 + labels2, loc='best')


    report.add_figure(
        plt.gcf(),
        f"Step 03 -- Energy Spectrum of the Input Signal (signal type = {signal_type})"
    )

    plt.show()

    # Plot cumulative for lambda > 0 only
    fig, ax = plt.subplots(figsize=(10, 5))

    # Filter out the first eigenvalue (lambda = 0)
    filtered_eigenvalues = eigenvalues[1:]
    filtered_energy_spectrum = energy_spectrum[1:]

    ax.semilogy(
        filtered_eigenvalues,
        filtered_energy_spectrum,
        marker='o',
        markersize=2,
        linestyle='',
        label='Energy spectrum'
    )

    ax2 = ax.twinx()

    cum_pos = 100 * np.cumsum(energy_spectrum[1:]) / np.sum(energy_spectrum[1:])

    ax2.plot(
        filtered_eigenvalues,
        cum_pos,
        marker='_',
        color='red',
        linestyle='-',
        markersize=2,
        label='Cumulative energy'
    )

    # Labels and title
    ax.set_title(f"Energy Spectrum of the Input Signal (signal type = {signal_type}) and λ>0")
    ax.set_xlabel(r"Eigenvalue $\lambda$")
    ax.set_ylabel(r"Energy Spectrum ($|\hat{y}|^2$)")
    ax2.set_ylabel("Cumulative Energy (%)")
    ax2.set_ylim(0, 101)

    # Combined legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax.legend(lines1 + lines2, labels1 + labels2, loc='best')

    report.add_figure(
        plt.gcf(),
        f"Step 03 -- Energy Spectrum of the Input Signal (signal type = {signal_type}) and λ>0"
    )

    plt.show()

    return energy_spectrum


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

    print("\n============================================================")
    print("STEP 00 - Initialization")
    print("============================================================")

    # 2. Set display formatting
    my_tools.setup_numpy_formatting()

    # 3. Load Configuration from YAML file into config dictionary and load values into separate dictionaries
    config = load_config("spectral_case_config_step_3.yaml")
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
    G = load_graph(graph_config, report)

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
        signal_x = create_signal(G, signal_type, smooth_signal, upper_limit_random_signal, random_seed, report)
    else:
        print("\n--No constant or smooth signal will be created.")


    # ---------------------------------------------
    # STEP 03. Obtain signal energy spectrum for the random signal
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 03 - Obtain Input Signal Energy Spectrum")
    print("============================================================")

    if signal_type in ["constant", "background", "events"]:
        signal_energy_spectrum = obtain_signal_energy_spectrum(G, signal_type, signal_x, report)

    return

# ============================================================
# 4. MAIN EXECUTION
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

    with redirect_stdout(my_tools.Tee(sys.stdout, console_output)):
        run_experiment(report)


    # ---------------------------------------------
    # STEP 02. Finalize Reporting
    # ---------------------------------------------

    report.set_console_output(console_output.getvalue())

    # Generate report
    report_dir = Path(__file__).parent / "reports"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"check_1_1_step_3_{timestamp}.html"
    report.save(report_path)
    print(f"\n\n--REPORT GENERATED: {report_path}")

# ============================================================
# 5. ENTRY POINT
# ============================================================
if __name__ == "__main__":
    main()

    """
    # ---------------------------------------------
    # STEP 03. Filter random signal using the wavelet filter bank, and calculate error between spatial and spectral energy
    # ---------------------------------------------
    # since there will be corrections of the same signal, the following naming convention is used:
    # {variable}_x: variable in raw x units
    # {variable}_y: variable in y units (either input to filter or output from filter)
    print("\n============================================================")
    print("STEP 03 - Filter Signal: Filter the Signal and Compare Spatial and Spectral Energy")
    print("============================================================")

    # 1. Correct input signal by multiplying it by the square root of the degree of each node
    rescaled_smooth_y = rescaled_smooth_x.copy()
    rescaled_smooth_y *= np.sqrt(G.dw)   # Correct input from x to y-signal for filtering

    # Take fourier tranform of the input signal
    rescaled_smooth_y_hat = G.U.T @ rescaled_smooth_y

    # 2. Filter the signal using the wavelet filter bank
    print(f"\n--Filtering the signal using the wavelet filter bank:")
    filtered_y = wavelet_filter.filter(rescaled_smooth_y, method='exact')  # Use 'exact' method for accurate filtering)
    print(f"  Wavelet coefficients shape: {filtered_y.shape}")

    # 3. Spatial and spectral energy comparison for each filter
    print(f"\n--Spatial and spectral energy comparison for each filter:")
    spatial_energy_filtered_y = []
    spectral_energy_filtered_y = []
    responses = wavelet_filter.evaluate(G.e)

    for j in range(wavelet_filter.n_filters):
        if j == 0:
            label = "\n  Low-pass (Filter 0)"
        else:
            scale_val = wavelet_filter.scales[j - 1]
            label = f"\n  Wavelet {j} (scale = {my_tools.smart_float_format(scale_val)})"

        print(f"  {label}:")
        # spatial energy of filter j before correction (as Hammond's equation 46 ) Σₙ|W(t,n)|² = Σ_ℓ g(tλ_ℓ)²ŷ_ℓ²
        spatial_energy_filtered_y.append(np.sum(np.abs(filtered_y)[:, j] ** 2))  # compute energy before correction

        # Compute the spectral energy of the filtered signal
        spectral_energy_filtered_y.append(np.sum(rescaled_smooth_y_hat ** 2 * responses[j] ** 2))

        # print results
        print(f"  Filtered y-signal spatial energy: {my_tools.smart_float_format(spatial_energy_filtered_y[j])}")
        print(f"  Filtered y-signal spectral energy: {my_tools.smart_float_format(spectral_energy_filtered_y[j])}")
        print(f"  Energy difference (spectral - spatial): {my_tools.smart_float_format(spectral_energy_filtered_y[j] - spatial_energy_filtered_y[j])}")

    # 4. Totals spatial and spectral energy comparison for all filters
    total_spatial_energy_filtered_y = np.sum(np.array(spatial_energy_filtered_y))
    total_spectral_energy_per_filter = np.sum(np.array(spectral_energy_filtered_y))
    G_lambda = np.sum(np.abs(responses) ** 2, axis=0)
    total_spectral_energy_filtered_y = np.sum(rescaled_smooth_y_hat ** 2 * G_lambda)

    print(f"\n--Total spatial and spectral energy comparison for all filters:")
    print(f"  Total filtered y-signal spatial energy: {my_tools.smart_float_format(total_spatial_energy_filtered_y)}")
    print(f"  Total filtered y-signal spectral energy: {my_tools.smart_float_format(total_spectral_energy_filtered_y)}")
    print(f"  Total spectral energy per filter: {my_tools.smart_float_format(total_spectral_energy_per_filter)}")
    print(f"  Total spectral difference (energy per filter - filtered y-signal): {my_tools.smart_float_format(total_spectral_energy_per_filter - total_spectral_energy_filtered_y)}")
    print(f"  Total energy difference (spectral - spatial): {my_tools.smart_float_format(total_spectral_energy_filtered_y - total_spatial_energy_filtered_y)}")

    # print energy share per band
    print(f"\n--Energy share per band:")
    headers = ["Band", "Share %"]
    col_alignment = ("left", "right")
    float_format = ("", ".4f")
    rows = []

    for j in range(0, wavelet_filter.n_filters):
        label = "Low-pass" if j == 0 else f"Wavelet {j}"
        energy_share = spatial_energy_filtered_y[j] / total_spatial_energy_filtered_y * 100
        rows.append([label,energy_share])

    print(tabulate(rows, headers=headers, tablefmt="github", colalign=col_alignment, floatfmt=float_format))

    # 5. Correct the filtered signal by dividing it by the square root of the degree of each node
    filtered_x = filtered_y / np.sqrt(G.dw)[:, None]

    # 6. Print filtered values at nodes 96, 101, and 115 for each filter (96 and 115 are twin nodes)
    print(f"\n--Filtered signal values at nodes 96, 101, and 115 for each filter:")
    for j in range(wavelet_filter.n_filters):
        if j == 0:
            label = "\n  Low-pass (Filter 0)"
        else:
            scale_val = wavelet_filter.scales[j - 1]
            label = f"\n  Wavelet {j} (scale = {my_tools.smart_float_format(scale_val)})"
        print(f"  {label}:")
        print(f"  Filtered signal values at nodes:")
        print(f"    Node 96: {my_tools.smart_float_format(filtered_x[96, j])}")
        print(f"    Node 101: {my_tools.smart_float_format(filtered_x[101, j])}")
        print(f"    Node 115: {my_tools.smart_float_format(filtered_x[115, j])}")
        print(f"  Difference between node 96 and node 115: {my_tools.smart_float_format(filtered_x[96, j] - filtered_x[115, j])}")
        print(f"  First 20 elements:")
        print(f"    {filtered_x[:20, j]}")

    # Perform identity check for twin nodes 96 and 115 using the wavelet filter bank
    # what we are checking is that the difference between the filtered values at nodes 96 and 115
    # should be equal to g_j(1) * (input signal[96] - input signal[115]):
    # ψ₉₆ − ψ₁₁₅ = gⱼ(1)·(δ₉₆ − δ₁₁₅)

    # print filtered values differences for node 96 and 115 by band
    print(f"\n--Identity check for Node 96 and 115 difference by band (ψ₉₆ − ψ₁₁₅ = gⱼ(1)·(δ₉₆ − δ₁₁₅)):")
    headers = ["Band", "g_j(1)", "Predicted", "Observed"]
    col_alignment = ("left", "right", "right", "right")
    float_format = ("", ".3e", ".3e", ".3e")
    rows = []

    g_at_1 = wavelet_filter.evaluate(1.0)          # shape (n_filters,)
    twin_difference_x = rescaled_smooth_x[96] - rescaled_smooth_x[115]

    for j in range(0, wavelet_filter.n_filters):
        if j == 0:
            label = "Low-pass"
            g_j_1 = g_at_1[j]
            rows.append([label, g_j_1, 0.0, 0.0])
        else:
            label = f"Wavelet {j}"
            g_j_1 = g_at_1[j]
            predicted = g_j_1 * twin_difference_x
            observed = filtered_x[96, j] - filtered_x[115, j]
            rows.append([label, g_j_1, predicted, observed])

    print(tabulate(rows, headers=headers, tablefmt="github", colalign=col_alignment, floatfmt=float_format))
    """



