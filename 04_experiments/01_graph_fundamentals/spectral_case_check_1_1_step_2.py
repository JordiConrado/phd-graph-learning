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


def main():
    # 1. Generate a clean, readable timestamp
    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Print the entire parsed dictionary cleanly
    print("============================================================")
    print(f"Experiment Run: {run_timestamp}")
    print("============================================================")
    print("--- Experiment Configuration Settings ---")
    print(yaml.dump(cfg, sort_keys=False).strip(), flush=True)
    print("------------------------------------------------------------")
    # print summary of steps
    print("--- Experiment Steps Summary ---")
    print("STEP 00 - Minnesota Graph Initialization")
    print("STEP 06 - Placeholder for future analysis or experiments")
    print("STEP 07 - Wavelet Analysis: Create Wavelet Filter Bank")
    print("STEP 08 - Wavelet Analysis: Wavelet Frames and Frames Bounds")
    print("STEP 09 - Random Signal: Create Random Signal and Smooth it")
    print("STEP 10 - Filter Signal: Filter the Signal and Compare Spatial and Spectral Energy")
    print("STEP 11 - Atom Analysis: Visualize Wavelet Atoms in the Vertex Domain")
    print("STEP 12 - Atom Analysis: Calculate Effective Support and Hop Radius")
    print("STEP 13 - Atom Analysis: Radial Profiles")
    print("STEP 14 - Atom Analysis: Zero-Sum Check")
    print("============================================================")

    # region Section 00
    # ---------------------------------------------
    # 00. Minnesota graph initialization
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 00 - Minnesota Graph Initialization")
    print("============================================================")

    # graph_class will contain the name of the graph from the configuration file, e.g., "Minnesota"
    graph_class = getattr(graphs, p_graph_name)
    # Create an intermediate graph where weights are boolean, and convert to float
    G_orig = graph_class(connected=True)
    W_float = G_orig.W.astype(float)

    # Create graph with float weights
    G = graphs.Graph(W_float, coords=G_orig.coords)

    # Print atoms
    print("\n-- Atoms Data:")
    headers = ["Node", "Region", "Degree", "Role"]
    rows = []
    for atom in p_atom_centers:
        rows.append([atom['node'], atom['region'], atom['degree'], atom['role']])

    print(tabulate(rows, headers=headers, tablefmt="github"))

    # normalize the Laplacian matrix and computer the Fourier basis
    laplacian_type = 'normalized'  if p_normalized_graph else 'combinatorial'
    G.compute_laplacian(lap_type=laplacian_type)
    G.compute_fourier_basis()

    eigenvalues = G.e
    eigenvectors = G.U


    # region Section 06
    # ---------------------------------------------
    # STEP 06 - Emtpy
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 06 - Placeholder for future analysis or experiments")
    print("============================================================")
    print("")


    # ---------------------------------------------
    # STEP 07. Wavelet Analysis: Create Wavelet Filter Bank
    # ---------------------------------------------
    #p_Nf = 6            # 1 low-pass + (Nf - 1) band-pass filters
    #lpfactor = 20     # lmin = lmax / lpfactor (PyGSP default)
    #normalize = False #True #False  # band-pass multiplied by sqrt(s) in the spectral domain

    print("\n============================================================")
    print("STEP 07 - Wavelet Analysis: Create Wavelet Filter Bank")
    print("============================================================")

    if p_wavelet_type == "MexicanHat":
        print("\n--Mexican hat Wavelet Filter Bank — Spectral Kernels")
        print("--Low-pass kernel:")
        print("  h(λ)=(1.2/e)·exp(-(λ/(0.4·l_min))^4)")
        print("  where l_min = λ_max / lpfactor")
        print("  h(0) = 1.2 / e = {:.6f}".format(1.2 / np.e))

        print("--Band-pass kernels:")
        print("  g_j(λ) is wavelet j, using scale scale_j")
        if p_normalize:
            print("  g_j(λ) = sqrt(scale_j) * (scale_j * λ) * exp(-scale_j * λ)")
        else:
            print("  g_j(λ) = (scale_j * λ) * exp(-scale_j * λ)")

        print("  j = 1, ..., {}".format(p_Nf - 1))
        print("  g_j(0) = 0")
        print("  g_j(1) = scale_j * exp(-scale_j)"
              if not p_normalize else
              "  g_j(1) = scale_j^(3/2) * exp(-scale_j)")

        print("--Configurationg parameters:")
        print(f"  Wavelet type: {p_wavelet_type}")
        print(f"  Number of filters (Nf): {p_Nf}")
        print(f"  Low-pass factor (lpfactor): {p_lpfactor}")
        print(f"  Normalize: {p_normalize}")

        print(f"\n  {p_wavelet_type} Wavelet filter bank created")

    print("\n--Wavelet eigenvalues:")
    # lmax and lmin are used to compute the scales of the wavelet filter bank.
    # lmax is the maximum eigenvalue of the graph Laplacian, and lmin is a design parameter (lmax / lpfactor).
    # both are used internally to compute the scales of the wavelet filter bank.
    # Obtain lmax which is the maximum eigenvalue of the graph Laplacian in the wavelet filter bank design
    lmax = np.max(eigenvalues)
    lmin = lmax / p_lpfactor
    print(f"  Maximum eigenvalue used in the Wavelet filter bank: {my_tools.smart_float_format(lmax)}")
    print(f"  Minimum eigenvalue used in the Wavelet filter bank: {my_tools.smart_float_format(lmin)}")
    print(f"\n  Compare G.lmax with the maximum eigenvalue of the graph:")
    print("  G.lmax:", my_tools.smart_float_format(G.lmax), "| max eigenvalue:", my_tools.smart_float_format(lmax), "| equal:", np.isclose(G.lmax, lmax))

    wavelet_class = getattr(filters, p_wavelet_type)
    wavelet_filter = wavelet_class(G, Nf=p_Nf, lpfactor=p_lpfactor, normalize=p_normalize)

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

    report.add_figure(plt.gcf(),"Step 6 -- Filter bank of Mexican Hat wavelets")
    plt.show()

    # Recompute the scales independently and compare with the filter's own
    Nscales = p_Nf - 1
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

    # ---------------------------------------------
    # STEP 08. Wavelet Analysis: Wavelet frames and frames bounds
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 08 - Wavelet Analysis: Wavelet Frames and Frames Bounds")
    print("Hammond Theorem 5.6: If the wavelet filter bank is complete, "
          "then it should form a frame, and we can compute the frame bounds A and B.")
    print("============================================================")
    print("")

    responses = wavelet_filter.evaluate(G.e)  # evaluate at the eigenvalues of the graph
    # compute the sum of squares of the responses for each eigenvalue
    G_lambda = np.sum(np.abs(responses)**2, axis=0)

    # Calculate A and B for the frame bounds
    A = np.min(G_lambda)
    B = np.max(G_lambda)

    print(f"  Frame bounds: A = {my_tools.smart_float_format(A)}, B = {my_tools.smart_float_format(B)}")
    # Check Frame ratio B/A
    print(f"  Frame ratio B/A: {my_tools.smart_float_format(B/A)}")

    # Obtain eigenvalues for A and B
    eigenvalues_A = G.e[np.argmin(G_lambda)]
    eigenvalues_B = G.e[np.argmax(G_lambda)]
    print(f"  Eigenvalue for A: {my_tools.smart_float_format(eigenvalues_A)}")
    print(f"  Eigenvalue for B: {my_tools.smart_float_format(eigenvalues_B)}")

    # Plot the frame bounds G_lambda
    fig, ax = plt.subplots(figsize=(11, 6), layout='constrained')

    # Individual wavelet contributions
    for j in range(responses.shape[0]):
        ax.plot(
            G.e,
            np.abs(responses[j, :]) ** 2,
            linewidth=1.2,
            alpha=0.75,
            label=f"Wavelet scale {j + 1}"
        )

    # Total G(lambda), including scaling function
    ax.plot(
        G.e,
        G_lambda,
        color="black",
        linewidth=2.5,
        label=r"Total $G(\lambda)$",
    )

    # Frame bounds
    ax.axhline(A, color="gray", linestyle="--", label=fr"$A={my_tools.smart_float_format(A)}$")
    ax.axhline(B, color="gray", linestyle=":", label=fr"$B={my_tools.smart_float_format(B)}$")

    ax.set_xlabel(r"Eigenvalue $\lambda$")
    ax.set_ylabel("Squared filter response")
    ax.set_title(r"Spectral Coverage of the Wavelet Bank $G(\lambda)=h(\lambda)^2+\sum_{j=1}^{J}g(t_j\lambda)^2$")

    ax.grid(True, alpha=0.25)
    ax.legend()
    #plt.tight_layout()
    report.add_figure(plt.gcf(),"Step 8 -- Spectral Coverage of the Wavelet Bank")
    plt.show()

    # ---------------------------------------------
    # STEP 09. Random Signal: Create random signal and analyze its wavelet transform
    # ---------------------------------------------
    # since there will be corrections of the same signal, the following naming convention is used:
    # {variable}_x: variable in raw x units
    # {variable}_y: variable in y units (either input to filter or output from filter)
    print("\n============================================================")
    print("STEP 09 - Random Signal: Create Random Signal and Smooth it")
    print("============================================================")

    print(f"\n--Random signal will {('be smoothed with Heat filter' if p_smooth_signal else 'not be smoothed')}")
    # 1. Create a random signal on the graph, smooth the signal with a filter and
    # rescale it to the interval [0, 0.3] for visualization purposes
    if p_smooth_signal: #

        # 1. Generate a random signal on the graph with values between 0 and p_upper_limit_random_signal
        np.random.seed(42)  # For reproducibility
        # Generate a random signal on the graph with values between 0 and 0.3
        input_x = np.random.rand(G.N) * p_upper_limit_random_signal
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

        left_side = rescaled_smooth_x[96] - rescaled_smooth_x[115]
        h_at_1 = low_pass_filter.evaluate(1).item()
        rescaling_a = 0.3 / (rescale_max - rescale_min)
        right_side = (h_at_1 * rescaling_a * (input_x[96] - input_x[115]))
        print(f"  Filter value at frequency 1: {h_at_1}")
        print(f"  Rescaling factor: {rescaling_a}")
        print(f"  Verification - Left side (rescaled): {left_side}")
        print(f"  Verification - Right side (raw): {right_side}")
        print(f"  left side - right side = {left_side - right_side}")

    else:
        print("\n--Random signal need to be smoothed")
        return

    # ---------------------------------------------
    # STEP 10. Filter random signal using the wavelet filter bank, and calculate error between spatial and spectral energy
    # ---------------------------------------------
    # since there will be corrections of the same signal, the following naming convention is used:
    # {variable}_x: variable in raw x units
    # {variable}_y: variable in y units (either input to filter or output from filter)
    print("\n============================================================")
    print("STEP 10 - Filter Signal: Filter the Signal and Compare Spatial and Spectral Energy")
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

    # ---------------------------------------------
    # STEP 11. Atom analysis: visualize the wavelet atoms in the vertex domain
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 11 - Atom Analysis: Visualize Wavelet Atoms in the Vertex Domain")
    print("============================================================")

    # 0. Select two nodes from Minnesota graph. Node 1 in the twin cities area, and node 2 in the northeast tail of the graph
    # Not used at the moment, but could be used to find the nearest node to a given coordinate
    def nearest_node(G, target):
        distances = np.linalg.norm(G.coords - target, axis=1)
        node = np.argmin(distances)
        return node, G.coords[node], distances[node]

    # 1. Build new list of atoms with additional information: coordinates, label, and the wavelet atoms in both y and x units
    # we will add information to this list for each atom
    centers = []
    for c in p_atom_centers:
        n = c["node"]
        assert int(G.dw[n]) == c["degree"], f"node {n}: degree  {G.dw[n]} != {c['degree']}"
        delta_y = np.zeros(G.N)
        delta_y[n] = np.sqrt(G.dw[n])
        atoms_y = wavelet_filter.filter(delta_y, method='exact')
        centers.append({
            **c,                            # node, region, degree, role
            "coords": G.coords[n],
            "label": f"{c['region']} {c['role']} ({n})",
            "atoms_y": atoms_y,             # (N, 6) for the zero-sum in y
            "atoms_x": atoms_y / np.sqrt(G.dw)[:, None]
        })

    # 2. Print atoms data from centers
    print("\n-- Atoms Data:")
    headers = ["Node",
               "Region",
               "Degree",
               "Role",
               "Coords",
               "atoms_y",
               "atoms_x",
               "Label"
               ]
    col_alignment = ("right",   # Node
                     "left",    # Region
                     "right",   # Degree
                     "left",    # Role
                     "right",   # Coords
                     "right",   # atoms_y
                     "right",   # atoms_x
                     "left"     # Label
                     )
    float_format = ("",         # Node
                    "",         # Region
                    "",         # Degree
                    "",         # Role
                    "",         # Coords
                    "",         # atoms_y
                    "",         # atoms_x
                    ""          # Label
                    )
    rows =[]

    for c in centers:
        coords = f"({c['coords'][0]:.3f},{c['coords'][1]:.3f})"
        rows.append([c['node'],
                     c['region'],
                     c['degree'],
                     c['role'],
                     coords,
                     str(c['atoms_y'].shape),
                     str(c['atoms_x'].shape),
                     c['label']]
                    )
    print(tabulate(rows, headers=headers, tablefmt="github", colalign=col_alignment, floatfmt=float_format))

    # 4. Plot atoms using filter-specific color limits
    # 4.1 number of filters, number of atoms, and individual plot dimensions
    n_filters = wavelet_filter.Nf
    n_atoms = len(centers)
    width_per_filter = 5
    height_per_atom = 5

    # 4.2 Create figure with a dedicated third row for colorbars and figure settings
    # Vertex size for plotting
    G.plotting['vertex_size'] = 2

    # Create the figure
    fig = plt.figure(
        figsize=(
            width_per_filter * n_filters,
            height_per_atom * n_atoms + 1
        ),
        layout = 'constrained'
    )

    # Create a grid specification for the subplots
    gs = fig.add_gridspec(
        n_atoms + 1,
        n_filters,
        height_ratios=[1] * n_atoms + [0.04]
    )

    # Create axes
    axes = [
        [fig.add_subplot(gs[i, j]) for j in range(n_filters)]
        for i in range(n_atoms)
    ]

    # Dedicated colorbar axes (one per filter and shared across all atoms)
    cbar_axes = [
        fig.add_subplot(gs[-1, j])
        for j in range(n_filters)
    ]

    # Calculate common limits for each filter across all atom centers
    vmax = [
        max(np.max(np.abs(center["atoms_x"][:, j])) for center in centers)
        for j in range(n_filters)
    ]

    # 4.3 Plot the atoms
    # outer loop over centers (determines the rows of the figure)
    for i, center in enumerate(centers):

        # innter loop over filters (determines the columns of the figure)
        for j in range(n_filters):

            vmax_j = vmax[j]
            vmin_j = -vmax_j

            G.plot_signal(
                center["atoms_x"][:, j],
                ax=axes[i][j],
                colorbar=False,
                limits=(vmin_j, vmax_j)
            )

            filter_name = "Low-pass" if j == 0 else f"Wavelet {j}"
            axes[i][j].set_title(f"{center['label']} - {filter_name}")

    # 4.4 Add shared colorbars, one per filter
    for j in range(n_filters):
        sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=plt.Normalize(vmin=-vmax[j], vmax=vmax[j]))
        sm.set_array([])
        fig.colorbar(sm, cax=cbar_axes[j], orientation='horizontal')

    # 4.5 Add a super title for the entire figure
    fig.suptitle(
        "Graph wavelet atoms: Rows indicate atom centers, and columns indicate Filters",
        fontsize=16
    )

    # 5. Finish Step
    #plt.tight_layout()
    report.add_figure(fig,f"Step 11 -- Graph wavelet atoms - Rows indicate atoms centers, and columns indicate Filters)")
    plt.show()

    print("\n--Atom analysis completed. The wavelet atoms in the vertex domain have been plotted.")

    # ---------------------------------------------
    # STEP 12. Atom analysis: Calculate the effective support for each atom and compare with the theoretical support
    # A node is inside the support of an atom if its absolute value is greater than a small threshold (0.1)
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 12 - Atom Analysis: Calculate Effective Support and Hop Radius")
    print("A node is inside the effective support of an atom if its absolute value is greater than a small threshold (0.1)")
    print("Effective support includes the set of nodes where node's value exceeds the 10% (SUPPORT_THRESHOLD) of the atom's maximum value,")
    print("while the hop radius indicates how far the influence of the atom extends in terms of graph distance.")
    print("============================================================")

    # At this point, we have the atoms for both the Twin Cities and Northeast nodes.
    # the atoms have been corrected.
    # Helper function to calculate the effective support of an atom

    SUPPORT_THRESHOLD = 0.1  # Threshold for effective support
    def effective_support(atom, threshold=SUPPORT_THRESHOLD):
        max_value = np.max(np.abs(atom))

        support = np.where(
            np.abs(atom) > threshold * max_value
        )[0]

        return support

    # Calculate the support for each atom
    for c in centers:
        # Calculate the hop distances from the center node to all other nodes and store in NxN hops matrix
        hops = csgraph.shortest_path(G.W, directed=False, indices=c["node"], unweighted=True)
        c["hops"] = hops
        c["support_thresholsd"] = SUPPORT_THRESHOLD
        c["support"], c["support_size"], c["radius"] = [], [], []
        for j in range(n_filters):
            s = effective_support(c["atoms_x"][:, j], SUPPORT_THRESHOLD)
            c["support"].append(s)
            c["support_size"].append(len(s))
            c["radius"].append(int(hops[s].max()))

    # Print on table format
    print(f"\n--Effective support and Radius for each atom center:")
    for c in centers:
        print(f"\n{c['label']}:")
        headers = ["Band",
                   "Support (nodes)",
                   "Radius (hops)"
                   ]
        col_alignment = ("left",    # Band
                         "right",   # Support (nodes)
                         "right",   # Radius (hops)
                         )
        float_format = ("",  # Band
                        "",  # Support (nodes)
                        "",  # Radius (hops)
                        )
        rows = []

        for j in range(n_filters):
            label = "Low-pass" if j == 0 else f"Wavelet {j}"
            rows.append((label, c['support_size'][j], c['radius'][j]))
        print(tabulate(rows,headers=headers, tablefmt="github", colalign=col_alignment, floatfmt=float_format))

    # ---------------------------------------------
    # STEP 13. Atom Analysis: Radial profile of each atom
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 13 - Atom Analysis: Radial Profiles")
    print("Normalized (against max |atom_value|) atom values against hop distance from the center node")
    print("============================================================")

    #def hop_distances(G, center_node):
    #    """Hop distance from center_node to every node (unweighted shortest path)."""
    #    return csgraph.shortest_path(G.W, directed=False, indices=center_node, unweighted=True)

    # 1. Prepare radial profile plot data for each atom center
    n_filters = wavelet_filter.Nf
    n_atoms = len(centers)
    width_per_filter = 5
    height_per_atom = 5
    G.plotting['vertex_size'] = 2
    max_hops = 25  # maximum hop distance to consider for radial profile
    rng = np.random.default_rng(0)  # horizontal jitter only, for visibility

    # 2 Plot the radial profiles of the wavelet atoms for each atom center and filter
    # 2.1 Create the figure
    fig = plt.figure(
        figsize=(
            width_per_filter * n_filters,
            height_per_atom * n_atoms
        ),
        layout = 'constrained'
    )

    # 2.2 Create a grid specification for the subplots
    gs = fig.add_gridspec(
        n_atoms,
        n_filters,
        height_ratios=[1] * n_atoms
    )

    # 2.3 Create axes
    axes = [
        [fig.add_subplot(gs[i, j]) for j in range(n_filters)]
        for i in range(n_atoms)
    ]

    # 2.4 Plot the radial profiles. Outer loop over centers (determines the rows of the figure)
    for r, c in enumerate(centers):
        node = c["node"]
        name = c["label"]
        atoms = c["atoms_x"]
        dist = c["hops"]

        # Inner loop over filters (determines the columns of the figure)
        for j in range(n_filters):
            atom = atoms[:, j]
            a = atom / np.max(np.abs(atom))          # normalized to its own max |value|; sign kept
            k_max = np.argmax(np.abs(atom))
            mask = dist <= max_hops
            x = dist[mask] + rng.uniform(-0.15, 0.15, mask.sum())
            ax = axes[r][j]
            ax.scatter(x, a[mask], s=6, alpha=0.5)

            # Highlight the maximum value of the atom
            ax.scatter(dist[k_max], a[k_max], s=40, facecolors='none', edgecolors='k')

            ax.axhline(0.0, color='grey', lw=0.5)
            ax.axhline(0.1, color='grey', lw=0.5, ls='--')    # support threshold
            ax.axhline(-0.1, color='grey', lw=0.5, ls='--')
            filter_name = "Low-pass" if j == 0 else f"Wavelet {j}"
            ax.set_title(f"{c['label']} - {filter_name}")
            if r == len(centers) - 1:
                ax.set_xlabel("hop distance from node")
        axes[r][0].set_ylabel("atom / max|atom|")

    # fig.tight_layout()
    report.add_figure(fig,"Step 13 -- Radial profiles of wavelet atoms")
    plt.show()

    print(f"\n--Step 13: The radial profiles of the wavelet atoms have been plotted for each atom center and filter.")

    # 3. Additional metrics to analyze radial profiles and incorporate them to dictionary of centers
    for c in centers:

        center_node = c["node"]
        atoms = c["atoms_x"]
        hops = c["hops"]

        # Initialize metrics lists for each center
        # The resulting structure centers structure will include the following metrics for each atom,
        # and each will consist of a list of length n_filters (one value per filter)
        metric_names = [
            "center_value", "max_value", "max_node", "max_hop", "max_degree",
            "center_to_max", "min_value", "min_node", "min_hop",
            "min_degree", "min_to_center"
        ]

        # Initialize empty lists for each metric in the center dictionary
        for metric in metric_names:
            c[metric] = []

        # Calculate metrics for each filter
        for j in range(n_filters):
            atom = atoms[:, j]                  # shape (N,) - node values of the atom for filter j
            abs_atom = np.abs(atom)

            center_value = atom[center_node]    # value of the atom at the center node

            # Maximum absolute coefficient
            max_node = np.argmax(abs_atom)      # node with maximum value in the atom
            max_value = atom[max_node]          # max value in the atom

            c["center_value"].append(center_value)
            c["max_value"].append(max_value)
            c["max_node"].append(max_node)
            c["max_hop"].append(int(hops[max_node]))
            c["max_degree"].append(int(G.dw[max_node]))

            c["center_to_max"].append(
                center_value / max_value
                if not np.isclose(max_value, 0.0)
                else np.nan
            )

            # Minimum signed coefficient (Mexican-hat ring)
            min_node = np.argmin(atom)          # node with minimum value in the atom
            min_value = atom[min_node]          # min value in the atom

            c["min_value"].append(min_value)
            c["min_node"].append(min_node)
            c["min_hop"].append(int(hops[min_node]))
            c["min_degree"].append(int(G.dw[min_node]))
            c["min_to_center"].append(
                min_value / center_value
                if not np.isclose(center_value, 0.0)
                else np.nan
            )
    # print the metrics for each atom
    print(f"\n--Radial analysis for each atom:")
    for c in centers:

        print(f"\n{c['label']}:")

        headers = ["Band",
                   "Center Value",
                   "Max Value",
                   "Max Node",
                   "Max Hops",
                   "Max Degree",
                   "Center to Max",
                   "Min Value",
                   "Min Node",
                   "Min Hops",
                   "Min Degree",
                   "Min to Center"
                   ]
        col_alignment = ("left",    # Band
                         "right",   # Center Value
                         "right",   # Max Value
                         "right",   # Max Node
                         "right",   # Max Hops
                         "right",   # Max Degree
                         "right",   # Center to Max
                         "right",   # Min Value
                         "right",   # Min Node
                         "right",   # Min Hops
                         "right",   # Min Degree
                         "right",   # Min to Center
                         )
        float_format = ("",     # Band
                        ".5f",  # Center Value
                        ".5f",  # Max Value
                        "",     # Max Node
                        "",     # Max Hops
                        "",     # Max Degree
                        ".5f",  # Center to Max
                        ".5f",  # Min Value
                        "",     # Min Node
                        "",     # Min Hops
                        "",     # Min Degree
                        ".5f"   # Min to Center
                        )
        rows = []

        for j in range(n_filters):
            label = "Low-pass" if j == 0 else f"Wavelet {j}"
            rows.append([label,
                         c['center_value'][j],
                         c['max_value'][j],
                         c['max_node'][j],
                         c['max_hop'][j],
                         c['max_degree'][j],
                         c['center_to_max'][j],
                         c['min_value'][j],
                         c['min_node'][j],
                         c['min_hop'][j],
                         c['min_degree'][j],
                         c['min_to_center'][j]]
                        )
        print(tabulate(rows, headers=headers, tablefmt="github", colalign=col_alignment, floatfmt=float_format))

    # Twin nodes comparison for center 101
    c101 = next(c for c in centers if c["node"] == 101)
    a = c101["atoms_x"]
    print("\n--Symmetry check at 101 (atoms centred at 101, values at twins 96 and 115):")

    headers = ["Band",
               "atom(96)",
               "atom(115)",
               "96 - 115",
               "atom(101)"
               ]
    col_alignment = ("left",    # Band
                     "right",   # atom(96)
                     "right",   # atom(115)
                     "right",   # 96 - 115
                     "right",   # atom(101)
                     )
    float_format = ("",  # Band
                    ".5f",  # atom(96)
                    ".5f",  # atom(115)
                    ".3e",  # 96 - 115
                    ".5f",  # atom(101)
                    )
    rows = []

    for j in range(n_filters):
        label = "Low-pass" if j == 0 else f"Wavelet {j}"
        rows.append([label,a[96, j], a[115, j], a[96, j] - a[115, j], a[101, j]])

    print(tabulate(rows, headers=headers, tablefmt="github", colalign=col_alignment, floatfmt=float_format))

    # ---------------------------------------------
    # STEP 14. Atom Analysis: Degrees and zero-sum check
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 14 - Atom Analysis: Zero-Sum Check")
    print("Zero-sum check (normalized Laplacian, unit spike in x): ")
    print(" Σₖdₖ·atom-xₖ = Σₖ √dₖ·atom-yₖ = g(0)·dₙ for each atom")
    print(" With combinatorial laplacian, the zero-sum check is Σₖatomₖ = g(0)")
    print("============================================================")

    # perform zero-sum check
    # Σₖ dₖ·atomₖ for each filter
    # print(f"\n--Zero-sum check for each atom:")

    # Degree vector
    degrees = np.asarray(G.dw).flatten()
    g_at_0 = wavelet_filter.evaluate(0.0)  # shape (n_filters,)

    def zero_sum_check(atoms, degrees, node):

        headers = ["Band",
                   "Weighted Sum",
                   "g(0)·d_n",
                   "Relative Diff."
                   ]
        col_alignment = ("left",    # Band
                         "right",   # Weighted Sum
                         "right",   # g(0)·d_n
                         "right",   # Relative Diff.
                        )
        float_format = ("",     # Band
                        ".3e",  # atom(96)
                        ".3e",  # atom(115)
                        ".3e",  # 96 - 115
                        )
        rows = []
        # loop for every filter
        for j in range(atoms.shape[1]):
            atom = atoms[:, j]

            # Degree-weighted sum
            weighted_sum = np.sum(degrees * atom)

            label = "Low-pass" if j == 0 else f"Wavelet {j}"

            # Calculate the expected value based on the filter's response at frequency 0 and the degree of the center node
            weighted_g_at_0 = g_at_0[j] * G.dw[node]

            # difference relative to the total weighted sum of absolute values of the atom
            relative_difference = (weighted_sum - weighted_g_at_0) / np.sum(degrees * abs(atom))

            # Add rows to the table
            rows.append([label, weighted_sum, weighted_g_at_0, relative_difference])

        # Print the results in a tabular format
        print(tabulate(rows, headers=headers, tablefmt="github", colalign=col_alignment, floatfmt=float_format))

    for c in centers:
        node = c["node"]
        atoms_x = c["atoms_x"]
        print(f"\n--{c['label']}, node: {node}")
        zero_sum_check(atoms_x, degrees, node)

    # ---------------------------------------------
    # STEP 15. Neighborhood Analysis: Neitghborhood details for each atom center
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 15 - Neighborhood Analysis: Neighbor Details for Each Atom Center")
    print("============================================================")

    # 3. Neighborhood analysis: atom center neighbors data
    # 3.0 Convert adjacency matrix to compressed sparse row (CSR) format for efficient row access
    # In CSR, each row represents a node's connections, allowing for quick retrieval of neighbors and their degrees.
    W = G.W.tocsr()

    # Identify all degree-1 nodes
    leaf_nodes = np.where(G.dw == 1)[0]

    for c in centers:
        node = c["node"]
        center_degree = int(G.dw[node])
        hops = c["hops"]

        # --------------------------------------------------
        # 3.1. Immediate neighbors and their degrees
        # --------------------------------------------------
        neighbors = W.getrow(node).indices
        c["neighbors"] = [
            (int(n), int(G.dw[n]))
            for n in neighbors
        ]

        # --------------------------------------------------
        # 3.2. Number of neighbors with lower degree
        # --------------------------------------------------
        c["lower_degree_neighbors"] = sum(
            1 for n in neighbors
            if G.dw[n] < center_degree
        )

        # --------------------------------------------------
        # 3.3. Distance to the nearest degree-1 node
        # --------------------------------------------------
        leaf_distances = hops[leaf_nodes]

        reachable_leaf_distances = leaf_distances[
            np.isfinite(leaf_distances)
        ]

        c["nearest_degree1_hop"] = (
            int(np.min(reachable_leaf_distances))
            if len(reachable_leaf_distances) > 0
            else None
        )

        # --------------------------------------------------
        # 3.4. Nodes at exactly hop distance 2
        # --------------------------------------------------
        hop2_nodes = np.where(hops == 2)[0]

        c["hop2_nodes"] = [
            (int(n), int(G.dw[n]))
            for n in hop2_nodes
        ]

    # 3.5. Print neighborhood metrics

    print("\n-- Neighborhood Analysis")

    headers = ["Center",                # Atom center
               "Degree",                # Atom center degree
               "Immediate Neighbors",   # Immediate neighbors and their degrees
               "Lower-Degree",          # Number of neighbors with lower degree
               "Nearest Leaf",          # Distance to the nearest degree-1 node
               "Hop-2 Nodes"            # Nodes at exactly hop distance 2
               ]
    col_alignment = ("left",    # Center
                     "right",   # Degree
                     "left",    # Immediate Neighbors
                     "right",   # Lower-Degree
                     "right",   # Nearest Leaf
                     "left"     # Hop-2 Nodes
                     )
    float_format = ("",  # Center
                    "",  # Degree
                    "",  # Immediate Neighbors
                    "",  # Lower-Degree
                    "",  # Nearest Leaf
                    ""   # Hop-2 Nodes
                    )

    rows = []

    for c in centers:
        neighbors_str = ", ".join(
            f"{n}({d})" for n, d in c["neighbors"]
        )

        hop2_str = ", ".join(
            f"{n}({d})" for n, d in c["hop2_nodes"]
        )

        nearest_leaf = (
            str(c["nearest_degree1_hop"])
            if c["nearest_degree1_hop"] is not None
            else "N/A"
        )

        # Add the rows
        rows.append([
            c["label"],
            str(c["degree"]),
            neighbors_str,
            str(c["lower_degree_neighbors"]),
            nearest_leaf,
            hop2_str
        ])

    # Print the neighborhood analysis results in a tabular format
    print(tabulate(rows, headers=headers, tablefmt="github", colalign=col_alignment, floatfmt=float_format))

    # ---------------------------------------------
    # STEP 16. Twin nodes analysis: Identity Check
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 16 - Twin nodes Analysis: Identity Check")
    print("============================================================")
    # Perform identity check for twin nodes 96 and 115 using the wavelet filter bank
    # what we are checking is that the difference between the filtered values at nodes 96 and 115
    # should be equal to g_j(1) * (input signal[96] - input signal[115]):
    # ψ₉₆ − ψ₁₁₅ = gⱼ(1)·(δ₉₆ − δ₁₁₅).
    # Since we compare with atoms centered at nodes 96 and 115, the formula becomes:
    # ψ₉₆ − ψ₁₁₅ = gⱼ(1)
    # We will do this comparison for each filter for atoms centered at nodes 96 and 115

    print(f"\n--Identity check for Node 96 and 115 difference by band (ψ₉₆ − ψ₁₁₅ = gⱼ(1)·(δ₉₆ − δ₁₁₅)):")

    g_at_1 = wavelet_filter.evaluate(1.0)          # shape (n_filters,)
    atoms_x_values = {}

    for atom_center in [96,115]:
        # get the atom values for the center node
        center = next(c for c in centers if c["node"] == atom_center)
        atoms_x_values[96] = center["atoms_x"][96, :]
        atoms_x_values[115] = center["atoms_x"][115, :]
        # Difference between center node and twin node
        if atom_center == 96:
            atoms_difference = atoms_x_values[96] - atoms_x_values[115]
        else:
            atoms_difference = atoms_x_values[115] - atoms_x_values[96]

        print(f"\n--Atom centered at node {atom_center}:")

        headers = ["Band",                  # Band
                   "g_at_1",                # g at lambda=1.0
                   "Atom_at_96",            # Atom value at node 96
                   "Atom_at_115",           # Atom value at node 115
                   "Diff(Center - Twin)",   # Difference between center and twin node
                   "Diff with g_at_1"       # Difference with g_at_1
                   ]
        col_alignment = ("left",    # Band
                         "right",   # g at lambda=1.0
                         "right",   # Atom value at node 96
                         "right",   # Atom value at node 115
                         "right",   # Difference between center and twin node
                         "right"    # Difference with g_at_1
                         )
        float_format = ("",     # Band
                        ".4e",  # g at lambda=1.0
                        ".4e",  # Atom value at node 96
                        ".4e",  # Atom value at node 115
                        ".4e",  # Difference between center and twin node
                        ".4e"   # Difference with g_at_1
                        )

        rows = []

        # Add rows for each filter
        for j in range(0, wavelet_filter.n_filters):
            label = "Low-pass" if j == 0 else f"Wavelet {j}"
            rows.append([label, g_at_1[j], atoms_x_values[96][j], atoms_x_values[115][j], atoms_difference[j], atoms_difference[j] - g_at_1[j]])

        # Print the results in a tabular format
        print(tabulate(rows, headers=headers, tablefmt="github", colalign=col_alignment, floatfmt=float_format))

    # Get the atom values for the center node
    atom_at_96 = next(c for c in centers if c["node"] == 96)["atoms_x"]  # shape (N, n_filters)
    atom_at_115 = next(c for c in centers if c["node"] == 115)["atoms_x"]  # shape (N, n_filters)
    diff = atom_at_96 - atom_at_115  # shape (N, n_filters): ψ₉₆ − ψ₁₁₅ at every node, every band
    others = np.delete(diff, [96, 115], axis=0)  # shape (N-2, n_filters): ψ₉₆ − ψ₁₁₅ at every node except 96 and 115
    max_other = np.max(np.abs(others), axis=0)  # shape (n_filters,): max |ψ₉₆ − ψ₁₁₅| at every band, excluding nodes 96 and 115
    print("\n--Atoms centred at 96 and 115 compared at all other nodes (expected ≈ 0):")
    for j in range(wavelet_filter.n_filters):
        label = "Low-pass" if j == 0 else f"Wavelet {j}"
        print(f"  | {label:<11} | max |ψ96 − ψ115| over other nodes: {max_other[j]:.3e}")

if __name__ == "__main__":

    # Set display formatting
    my_tools.setup_numpy_formatting()

    # ---------------------------------------------
    # Load external configuration file
    # ---------------------------------------------
    # 1. Load configuration from YAML file
    with open("spectral_case_config.yaml", "r") as file:
        cfg = yaml.safe_load(file)

    # 2. Print the loaded configuration
    #print("--- Spectral Case Experiment Configuration ---")
    #pprint.pprint(cfg, sort_dicts=False)
    #print()
    #print("-----------------------------------------------\n")

    # 3. Extract parameters from the configuration
    # Graph
    p_graph_name = cfg["graph"]["graph_name"]
    p_normalized_graph = cfg["graph"]["normalized_graph"]

    # Spectral analysis
    spec = cfg["spectral_analysis"]
    p_tolerance = float(spec["tolerance"])
    p_residual = float(spec["residual"])
    p_pct_saturation = spec["pct_saturation"]
    p_analyze_spectrum_symmetry = spec["analyze_spectrum_symmetry"]
    p_meaningful_magnitude_threshold = float(spec["meaningful_magnitude_threshold"])
    p_analyze_lambda_1_multiplicity = spec["analyze_lambda_1_multiplicity"]
    p_multiplicity_tolerance = float(spec["multiplicity_tolerance"])
    p_analyze_degree_distribution = spec["analyze_degree_distribution"]

    # Wavelet analysis
    wav = cfg["wavelet_analysis"]
    p_wavelet_type = wav["wavelet_type"]
    p_Nf = wav["Nf"]
    p_lpfactor = wav["lpfactor"]
    p_normalize = wav["normalize"]

    # Random signal & Coordinates
    p_smooth_signal = cfg["random_signal"]["smooth_signal"]
    p_upper_limit_random_signal = cfg["random_signal"]["upper_limit_random_signal"]
    # p_twin_cities = tuple(cfg["coordinates"]["twin_cities"])
    # p_northeast_tip = tuple(cfg["coordinates"]["northeast_tip"])
    p_atom_centers = cfg["atom_centers"]

    # ---------------------------------------------
    # 0. Initialize reporting
    # ---------------------------------------------

    report = HTMLReport(title="Spectral Case Experiment Check_1_1, Step_2")

    console_output = StringIO()

    with redirect_stdout(my_tools.Tee(sys.stdout, console_output)):
        main()

    report.set_console_output(console_output.getvalue())

    # Generate report
    report_dir = Path(__file__).parent / "reports"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = report_dir / f"check_1_1_step_2_{timestamp}.html"

    report.save(report_path)

    print(f"\n\n--REPORT GENERATED: {report_path}")