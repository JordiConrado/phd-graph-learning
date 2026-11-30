import numpy as np
import matplotlib.pyplot as plt
import pygsp.utils
import yaml
import pprint
import my_tools

from pygsp import graphs, filters, plotting, utils
from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout
from datetime import datetime
from matplotlib.collections import PathCollection
from scipy.sparse.csgraph import connected_components
from reporting import HTMLReport


def plot_signed(G, signal, limit, title, ax, vertex_size=12, cmap="RdBu_r"):
    """Plot a signed graph signal with symmetric colour limits ±limit and a diverging colormap."""
    G.plot(signal, limits=(-limit, limit), colorbar=True, title=title,
           vertex_size=vertex_size, ax=ax)
    scatter = next(c for c in ax.collections if isinstance(c, PathCollection))
    scatter.set_cmap(cmap)
    scatter.set_clim(-limit, limit)
    return scatter


def print_signal_metrics(G, signal, description, spatial_energy_f=None, print_node_values=True):
    """Print the mean of the signal values grouped by node degree."""
    degrees = np.asarray(G.W.sum(axis=1)).ravel()
    signal = np.asarray(signal).ravel()

    print(f"\n--{description} metrics:")
    print(f"  Mean by node degree:")

    print(f"  | {'Degree':<11} | {'Nodes':<11} | {'Mean':<11} |")
    print(f"  |{'-' * 13}|{'-' * 13}|{'-' * 13}|")

    for degree in np.unique(degrees):
        values = signal[degrees == degree]
        print(
            f"  | {degree:<11} | "
            f"{len(values):<11} | "
            f"{values.mean():<11.5f} |"
        )

    print(f"\n  {description} shape: {signal.shape}")
    print(f"  {description} minimum value: {my_tools.smart_float_format(np.min(signal))}")
    print(f"  {description} maximum value: {my_tools.smart_float_format(np.max(signal))}")
    print(f"  {description} mean value: {my_tools.smart_float_format(np.mean(signal))}")
    print(f"  {description} spatial energy: {my_tools.smart_float_format(spatial_energy_f)}")

    if print_node_values:
        print(f"\n  First 20 elements of {description}:\n {signal[:20]}")

        # print x-signal values at nodes 96, 101, and 115
        print(f"\n  {description} value at node 96: {my_tools.smart_float_format(signal[96])}")
        print(f"  {description} value at node 101: {my_tools.smart_float_format(signal[101])}")
        print(f"  {description} value at node 115: {my_tools.smart_float_format(signal[115])}")


def main():
    # 1. Generate a clean, readable timestamp
    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Print the entire parsed dictionary cleanly
    print("============================================================")
    print(f"Experiment Run: {run_timestamp}")
    print("============================================================")
    print("--- Experiment Configuration Settings ---")
    print(yaml.dump(cfg, sort_keys=False).strip(), flush=True)
    print("============================================================")

    # ---------------------------------------------
    # 00. Minnesota graph initialization
    # ---------------------------------------------
    # graph_class will contain the name of the graph from the configuration file, e.g., "Minnesota"
    graph_class = getattr(graphs, p_graph_name)
    # Create an intermediate graph where weights are boolean, and convert to float
    G_orig = graph_class(connected=True)
    W_float = G_orig.W.astype(float)
    # Create graph with float weights
    G = graphs.Graph(W_float, coords=G_orig.coords)

    # normalize the Laplacian matrix and computer the Fourier basis
    laplacian_type = 'normalized'  if p_normalized_graph else 'combinatorial'
    G.compute_laplacian(lap_type=laplacian_type)
    G.compute_fourier_basis()

    eigenvalues = G.e
    eigenvectors = G.U

    # ---------------------------------------------
    # 06. Empty Section
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 06 - Placeholder for future analysis or experiments.")
    print("============================================================")
    print("")

    # ---------------------------------------------
    # 07. Wavelet Analysis: Create Wavelet Filter Bank
    # ---------------------------------------------
    #p_Nf = 6            # 1 low-pass + (Nf - 1) band-pass filters
    #lpfactor = 20     # lmin = lmax / lpfactor (PyGSP default)
    #normalize = False #True #False  # band-pass multiplied by sqrt(s) in the spectral domain

    print("\n============================================================")
    print("STEP 07 - Wavelet analysis: Create Wavelet Filter Bank:")
    print("============================================================")

    if p_wavelet_type == "MexicanHat":
        print("\n--Mexican hat Wavelet Filter Bank — Spectral Kernels")
        print("--Low-pass kernel:")
        print("  h(lambda) = (1.2 / e) * exp(-(lambda / (0.4 * l_min))^4)")
        print("  where l_min = lambda_max / lpfactor")
        print("  h(0) = 1.2 / e = {:.6f}".format(1.2 / np.e))

        print("--Band-pass kernels:")
        if p_normalize:
            print("  g_j(lambda) = sqrt(t_j) * (t_j * lambda) * exp(-t_j * lambda)")
        else:
            print("  g_j(lambda) = (t_j * lambda) * exp(-t_j * lambda)")

        print("  j = 1, ..., {}".format(p_Nf - 1))
        print("  g_j(0) = 0")
        print("  g_j(1) = {:.6f} * exp(-t_j) [without normalization]".format(1.0)
              if not p_normalize else
              "  g_j(1) = t_j^(3/2) * exp(-t_j)")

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

    report.add_figure(plt.gcf(),"Filter bank of Mexican Hat wavelets")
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

    # one loop only; row 0 is the low-pass
    print("\n--Wavelet Bank Summary:")
    print(f"  | {'Filter':<11} | {'Scale (s)':<11} | {'Lambda at peak':<14} | {'Value at peak':<13} | {'Value at λ=1':<12} | {'Edge?':<5} |")
    print(f"  |{'-' * 13}|{'-' * 13}|{'-' * 16}|{'-' * 15}|{'-' * 14}|{'-' * 7}|")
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
        print(f"  | {name:<11} | {scale_str:<11} | {peak_lambda:<14.5f} | {peak_value:<13.5f} | {response_at_1:<12.5f} | {('yes' if at_edge else 'no'):<5} |")

    # ---------------------------------------------
    # 08. Wavelet Analysis: Wavelet frames and frames bounds
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 08 - Wavelet Analysis: Wavelet frames and frames bounds:")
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
    fig, ax = plt.subplots(figsize=(11, 6))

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
        label=r"Total $G(\lambda)$"
    )

    # Frame bounds
    ax.axhline(A, color="gray", linestyle="--", label=fr"$A={my_tools.smart_float_format(A)}$")
    ax.axhline(B, color="gray", linestyle=":", label=fr"$B={my_tools.smart_float_format(B)}$")

    ax.set_xlabel(r"Eigenvalue $\lambda$")
    ax.set_ylabel("Squared filter response")
    ax.set_title(r"Spectral Coverage of the Wavelet Bank $G(\lambda)=h(\lambda)^2+\sum_{j=1}^{J}g(t_j\lambda)^2$")

    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    report.add_figure(plt.gcf(),"Spectral Coverage of the Wavelet Bank")
    plt.show()

    # ---------------------------------------------
    # 09. Random Signal: Create random signal and analyze its wavelet transform
    # ---------------------------------------------
    # since there will be corrections of the same signal, the following naming convention is used:
    # {variable}_x: variable in raw x units
    # {variable}_y: variable in y units (either input to filter or output from filter)
    print("\n============================================================")
    print("STEP 09 - Random Signal: Create random signal and smooth it:")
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
        print_signal_metrics(G, input_x, "Raw input x-signal", spatial_energy_input_x, print_node_values=True)

        # 2. Apply correction to the random signal by multiplying it by the square root of the degree of each node
        input_y = input_x.copy()
        input_y *= np.sqrt(G.dw)
        # Compute y-signal total energy in the vertex domain
        spatial_energy_input_y = np.sum(np.abs(input_y) ** 2)
        # Print y-signal metrics
        print_signal_metrics(G, input_y, "Degree-corrected input y-signal (y = D^{1/2}x)", spatial_energy_input_y, print_node_values=True)

        # 3. Apply a low-pass filter to smooth the y-signal
        print("\n--Applying a low-pass filter to smooth y-signal:")
        # Apply a low-pass filter to smooth the y- signal
        # PyGSP Heat filter is defined as exp(−scale·λ/λ_max) capped at 1
        low_pass_filter = filters.Heat(G, scale=20)  # scale is a smoothing parameter
        smooth_y = low_pass_filter.filter(input_y, method='exact')
        spatial_energy_smooth_y = np.sum(np.abs(smooth_y) ** 2)
        # Print uncorrected output signal metrics
        print_signal_metrics(G, smooth_y, "Output smoothed y-signal ( h(L_n)y )", spatial_energy_smooth_y, print_node_values=True)
        smooth_x = smooth_y.copy()
        smooth_x /= np.sqrt(G.dw)
        spatial_energy_smooth_x = np.sum(np.abs(smooth_x) ** 2)
        # Print corrected output signal metrics
        print_signal_metrics(G, smooth_x, "Output smoothed x-signal ( D^{-1/2}h(L_n)y )", spatial_energy_smooth_x, print_node_values=True)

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
        print_signal_metrics(G, rescaled_smooth_x, "Rescaled output x-signal using min-max", spatial_energy_rescaled_smooth_x,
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
        np.random.seed(42)  # For reproducibility
        f = np.random.randn(G.N)

        spatial_energy_f = np.sum(np.abs(f)**2)
        print(f"\n  Random signal shape: {f.shape}")
        print(f"  Random signal minimum value: {my_tools.smart_float_format(np.min(f))}")
        print(f"  Random signal maximum value: {my_tools.smart_float_format(np.max(f))}")
        print(f"  Random signal mean value: {my_tools.smart_float_format(np.mean(f))}")
        print(f"  Random signal spatial energy: {my_tools.smart_float_format(spatial_energy_f)}")

        print(f"\n  First 20 elements of the random signal:\n {f[:20]}")

    # ---------------------------------------------
    # 10. Filter random signal using the wavelet filter bank, and calculate error between spatial and spectral energy
    # ---------------------------------------------
    # since there will be corrections of the same signal, the following naming convention is used:
    # {variable}_x: variable in raw x units
    # {variable}_y: variable in y units (either input to filter or output from filter)
    print("\n============================================================")
    print("STEP 10 - Filter signal and compare spatial and spectral energy:")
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
    print(f"  | {'Band':<11} | {'Share':<11} |")
    print(f"  |{'-' * 13}|{'-' * 13}|")

    for j in range(0, wavelet_filter.n_filters):
        if j == 0:
            label = "Low-pass"
        else:
            label = f"Wavelet {j}"
        energy_share = spatial_energy_filtered_y[j] / total_spatial_energy_filtered_y * 100
        print(
            f"  | {label:<11} | "
            f"{my_tools.smart_float_format(energy_share, decimals=2)}%:<11 | "
        )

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

    # print filtered values differences for node 96 and 115 by band
    print(f"\n--Node 96 and 115 difference by band:")
    print(f"  | {'Band':<11} | {'g_j(1)':<11} | {'Predicted':<11} | {'Observed':<11} |")
    print(f"  |{'-' * 13}|{'-' * 13}|{'-' * 13}|{'-' * 13}|")

    g_at_1 = wavelet_filter.evaluate(1.0)          # shape (n_filters,)
    twin_difference_x = rescaled_smooth_x[96] - rescaled_smooth_x[115]

    for j in range(0, wavelet_filter.n_filters):
        if j == 0:
            label = "Low-pass"
            g_j_1 = g_at_1[j]

            print(
                f"  | {label:<11} | "
                f"{g_j_1:<11.3e} | "
                f"{0:<11.3e} | "
                f"{0:<11.3e} | "
            )
        else:
            label = f"Wavelet {j}"
            g_j_1 = g_at_1[j]
            predicted = g_j_1 * twin_difference_x
            observed = filtered_x[96, j] - filtered_x[115, j]

            print(
                f"  | {label:<11} | "
                f"{g_j_1:<11.3e} | "
                f"{predicted:<11.3e} | "
                f"{observed:<11.3e} | "
        )

    # ---------------------------------------------
    # 11. Atom analysis: visualize the wavelet atoms in the vertex domain
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 11: Atom analysis: visualizing the wavelet atoms in the vertex domain:")
    print("============================================================")

    # select two nodes from Minnesota graph. Node 1 in the twin cities area, and node 2 in the northeast tail of the graph
    def nearest_node(G, target):
        distances = np.linalg.norm(G.coords - target, axis=1)
        node = np.argmin(distances)
        return node, G.coords[node], distances[node]

    # 1. Define the target coordinates for the Twin Cities and Northeast tip of Minnesota graph
    # Target coordinates: (longitude, latitude)
    twin_cities = p_twin_cities
    northeast_tip = p_northeast_tip

    node_tc, coords_tc, dist_tc = nearest_node(G, twin_cities)
    node_ne, coords_ne, dist_ne = nearest_node(G, northeast_tip)

    print(f"  Twin Cities node: {node_tc}, coordinates: {coords_tc}")
    print(f"  Northeast node: {node_ne}, coordinates: {coords_ne}")

    # 2. Build delta signals for the two nodes
    delta_tc_x = np.zeros(G.N)
    delta_tc_x[node_tc] = 1.0

    delta_ne_x = np.zeros(G.N)
    delta_ne_x[node_ne] = 1.0

    # 3. Filter delta with the wavelet filter bank
    # Correct input
    delta_tc_y = delta_tc_x * np.sqrt(G.dw)
    delta_ne_y = delta_ne_x * np.sqrt(G.dw)
    # Filter
    atoms_tc_y = wavelet_filter.filter(delta_tc_y, method='exact')
    atoms_ne_y = wavelet_filter.filter(delta_ne_y, method='exact')
    # Correct output
    atoms_tc_x = atoms_tc_y / np.sqrt(G.dw)[:, None]
    atoms_ne_x = atoms_ne_y / np.sqrt(G.dw)[:, None]

    # 4. Plot atoms using filter-specific color limits
    n_filters = atoms_tc_x.shape[1]

    # Create figure with a dedicated third row for colorbars
    fig = plt.figure(figsize=(30, 11))

    gs = fig.add_gridspec(
        3, n_filters,
        height_ratios=[1, 1, 0.07],
        hspace=0.30,
        wspace=0.30
    )
    axes = np.empty((2, n_filters), dtype=object)
    cbar_axes = []
    G.plotting['vertex_size'] = 2

    for j in range(n_filters):

        axes[0, j] = fig.add_subplot(gs[0, j])
        axes[1, j] = fig.add_subplot(gs[1, j])

        cbar_axes.append(fig.add_subplot(gs[2, j]))

        # Calculate common limits for the two atoms of this filter
        vmax_j = max(
            np.max(np.abs(atoms_tc_x[:, j])),
            np.max(np.abs(atoms_ne_x[:, j]))
        )

        vmin_j = -vmax_j

        # Twin Cities
        G.plot_signal(
            atoms_tc_x[:, j],
            ax=axes[0, j],
            colorbar=False,
            limits=(vmin_j, vmax_j)
        )

        axes[0,j].set_title("TC - Low-pass (Filter 0)" if j == 0 else f"TC - Filter {j}")

        # Northeast
        G.plot_signal(
            atoms_ne_x[:, j],
            ax=axes[1, j],
            colorbar=False,
            limits=(vmin_j, vmax_j)
        )

        axes[1, j].set_title("NE - Low-pass (Filter 0)" if j == 0 else f"NE - Filter {j}")

        # Dedicated horizontal colorbar
        sm = plt.cm.ScalarMappable(
            cmap="viridis",
            norm=plt.Normalize(vmin=vmin_j, vmax=vmax_j)
        )
        sm.set_array([])

        fig.colorbar(
            sm,
            cax=cbar_axes[j],
            orientation='horizontal'
        )

    fig.suptitle(
        "Graph wavelet atoms: Twin Cities (top row) vs Northeast (bottom row)",
        fontsize=16
    )

    plt.tight_layout()
    report.add_figure(fig,f"Graph wavelet atoms - Twin Cities (Node {node_tc}) vs Northeast (Node {node_ne})")
    plt.show()

    # ---------------------------------------------
    # 12. Atom analysis: Calculate the effective support for each atom and compare with the theoretical support
    # A node is inside the support of an atom if its absolute value is greater than a small threshold (0.1)
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 12: Atom Analysis: Calculating the effective support for each atom:")
    print("A node is inside the effective support of an atom if its absolute value is greater than a small threshold (0.1)")
    print("============================================================")

    # At this point, we have the atoms for both the Twin Cities and Northeast nodes.
    # the atoms have been corrected.

    def effective_support(atom, threshold=0.1):
        max_value = np.max(np.abs(atom))

        support = np.where(
            np.abs(atom) > threshold * max_value
        )[0]

        return support

    # Calculate the support for each atom
    for j in range(n_filters):
        if j == 0:
            label = "Low-pass"
        else:
            label = f"Wavelet {j}"

        support_tc = len(effective_support(atoms_tc_x[:, j]))
        support_ne = len(effective_support(atoms_ne_x[:, j]))
        print(f"  {label:<9}: Twin Cities support = {support_tc} nodes, Northeast support = {support_ne} nodes")

    # ---------------------------------------------
    # 13. Atom Analysis: Calculate hop radius and where its maximum lies
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 13: Atom Analysis: Calculate hop radius for each atom")
    print("The hop radius is the maximum hop distance from the center node to any node in the effective support of the atom.")
    print("============================================================")

    from scipy.sparse.csgraph import shortest_path

    def atom_hop_radius(G, atom, center_node, threshold=0.1):

        # Identify nodes in the effective support
        support = np.where(
            np.abs(atom) > threshold * np.max(np.abs(atom))
        )[0]

        # Calculate shortest-path distances from center node
        distances = shortest_path(
            G.W,
            directed=False,
            indices=center_node,
            unweighted=True
        )

        # Distances to supported nodes
        support_distances = distances[support]

        # Maximum hop distance
        radius = int(np.max(support_distances))

        return radius, support, support_distances

    # Apply to each atom for Twin Cities node
    print(f"--Hop radius for Twin Cities node ({node_tc}):")
    threshold = 0.1

    for j in range(atoms_tc_x.shape[1]):

        radius, support, distances = atom_hop_radius(
            G,
            atoms_tc_x[:, j],
            node_tc,
            threshold
        )

        if j == 0:
            label = "Low-pass"
        else:
            label = f"Wavelet {j}"

        print(
            f"  {label:<9}: "
            f"Support = {len(support)} nodes, "
            f"Radius = {radius} hops"
        )

    # Appy to each atom for Northeast node
    print(f"\n--Hop radius for Northeast node ({node_ne}):")
    for j in range(atoms_ne_x.shape[1]):

        radius, support, distances = atom_hop_radius(
            G,
            atoms_ne_x[:, j],
            node_ne,
            threshold
        )

        if j == 0:
            label = "Low-pass"
        else:
            label = f"Wavelet {j}"

        print(
            f"  {label:<9}: "
            f"Support = {len(support)} nodes, "
            f"Hop radius = {radius}"
        )

    # ---------------------------------------------
    # 14. Atom Analysis: Radial profile of each atom
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 14: Atom Analysis: Radial profiles.")
    print("Normalized (against max |atom_value|) atom values against hop distance from the center node")
    print("============================================================")

    def hop_distances(G, center_node):
        """Hop distance from center_node to every node (unweighted shortest path)."""
        return shortest_path(G.W, directed=False, indices=center_node, unweighted=True)

    dist_tc_x = hop_distances(G, node_tc)
    dist_ne_x = hop_distances(G, node_ne)

    cases = [("Twin Cities", node_tc, atoms_tc_x, dist_tc_x),
             ("Northeast", node_ne, atoms_ne_x, dist_ne_x)]

    max_hops = 25
    rng = np.random.default_rng(0)  # horizontal jitter only, for visibility

    fig, axes = plt.subplots(len(cases), n_filters, figsize=(3.2 * n_filters, 6),
                             sharex=True, sharey=True)

    for r, (name, node, atoms, dist) in enumerate(cases):
        print(f"\n--{name} (node {node}, degree {int(G.dw[node])}):")
        for j in range(n_filters):
            atom = atoms[:, j]
            a = atom / np.max(np.abs(atom))          # normalized to its own max |value|; sign kept
            k_max = np.argmax(np.abs(atom))

            if j == 0:
                label = "Low-pass"
            else:
                label = f"Wavelet {j}"

            print(f"  {label:<9}: max |value| at node {k_max} (hop {int(dist[k_max])}), "
                  f"normalized value at center = {a[node]:+.3f}")

            mask = dist <= max_hops
            x = dist[mask] + rng.uniform(-0.15, 0.15, mask.sum())
            ax = axes[r, j]
            ax.scatter(x, a[mask], s=6, alpha=0.5)
            ax.scatter(dist[k_max], a[k_max], s=40, facecolors='none', edgecolors='k')  # the maximum
            ax.axhline(0.0, color='grey', lw=0.5)
            ax.axhline(0.1, color='grey', lw=0.5, ls='--')    # support threshold
            ax.axhline(-0.1, color='grey', lw=0.5, ls='--')
            ax.set_title(f"{name}\nFilter {j + 1}", fontsize=9)
            if r == len(cases) - 1:
                ax.set_xlabel("hop distance from node")
        axes[r, 0].set_ylabel("atom / max|atom|")

    fig.tight_layout()
    report.add_figure(fig,"Radial profiles of wavelet atoms")
    plt.show()

    # ---------------------------------------------
    # 15. Atom Analysis: Degrees and zero-sum check
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 15: Atom Analysis: Degrees and zero-sum checks:")
    print("Degree of nodes at maximum value of each atom")
    print("Zero-sum check (normalized Laplacian, unit spike in x): ")
    print(" Σₖdₖ·atom-xₖ = Σₖ √dₖ·atom-yₖ = g(0)·dₙ for each atom")
    print(" With combinatorial laplacian, the zero-sum check is Σₖatomₖ = g(0)")
    print("============================================================")
    # degree of node 1435 and node 96
    print(f"  Degree of Twin Cities node {node_tc}: {int(G.dw[node_tc])}")
    print(f"  Degree of Northeast node {node_ne}: {int(G.dw[node_ne])}")

    cases = [("Twin Cities", node_tc, atoms_tc_x, dist_tc_x),
             ("Northeast", node_ne, atoms_ne_x, dist_ne_x)]

    print(f"\n--Degrees of nodes at maximum of each atom:")

    # degree of the node at each Twin Cities and Northeast atom's maximum
    for r, (name, node, atoms, dist) in enumerate(cases):
        print(f"\n--{name}:")
        for j in range(n_filters):
            if j == 0:
                label = "Low-pass"
            else:
                label = f"Wavelet {j}"

            atom = atoms[:, j]
            k_max = np.argmax(np.abs(atom))
            print(f"  {label:<9}: max |value| at node {k_max} (degree {int(G.dw[k_max])}), value = {atom[k_max]:+.3f}")

    # perform zero-sum check
    # Σₖ dₖ·atomₖ for each filter
    print(f"\n--Zero-sum check for each atom:")

    # Degree vector
    degrees = np.asarray(G.dw).flatten()
    g_at_0 = wavelet_filter.evaluate(0.0)  # shape (n_filters,)

    def zero_sum_check(atoms, degrees, node):
        print(f"  | {'Band':<11} | {'Weighted Sum':<12} | {'g(0)·d_n':<11} | {'Relative Diff.':<14} |")
        print(f"  |{'-' * 13}|{'-' * 14}|{'-' * 13}|{'-' * 16}|")

        # loop for every filter
        for j in range(atoms.shape[1]):
            atom = atoms[:, j]

            # Degree-weighted sum
            weighted_sum = np.sum(degrees * atom)

            if j == 0:
                label = "Low-pass"
            else:
                label = f"Wavelet {j}"

            # Calculate the expected value based on the filter's response at frequency 0 and the degree of the center node
            weighted_g_at_0 = g_at_0[j] * G.dw[node]

            # difference relative to the total weighted sum of absolute values of the atom
            relative_difference = (weighted_sum - weighted_g_at_0) / np.sum(degrees * abs(atom))

            # print the results
            print(
                f"  | {label:<11} | "
                f"{weighted_sum:<12.3e} | "
                f"{weighted_g_at_0:<11.3e} | "
                f"{relative_difference:<14.3e} | "
            )

    print(f"\n--Twin Cities, node: {node_tc}")
    zero_sum_check(atoms_tc_x, degrees, node_tc)

    print(f"\n--Northeast, node: {node_ne}")
    zero_sum_check(atoms_ne_x, degrees, node_ne)

    """
    # ---------------------------------------------
    # 16. Atom Analysis: Adjust Radial profiles
    # multiply signal by D^(-1/2) and redo radial profile analysis
    # goal is to ensure the maximum of the atom is at the center node
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 16: Atom Analysis: Adjust Radial profiles:")
    print("============================================================")

    def hop_distances(G, center_node):
        ### Hop distance from center_node to every node (unweighted shortest path).
        return shortest_path(G.W, directed=False, indices=center_node, unweighted=True)

    dist_tc = hop_distances(G, node_tc_x)
    dist_ne = hop_distances(G, node_ne_x)

    atoms_x_tc = atoms_tc_x / np.sqrt(G.d)[:, None]  #Output correction: divide each atom by the square root of the degree of the corresponding node
    atoms_x_ne = atoms_ne_x / np.sqrt(G.d)[:, None]  #Output correction: divide each atom by the square root of the degree of the corresponding node

    cases = [("Twin Cities", node_tc_x, atoms_x_tc, dist_tc),
             ("Northeast", node_ne_x, atoms_x_ne, dist_ne)]

    max_hops = 25
    rng = np.random.default_rng(0)  # horizontal jitter only, for visibility

    fig, axes = plt.subplots(len(cases), n_filters, figsize=(3.2 * n_filters, 6),
                             sharex=True, sharey=True)

    for r, (name, node, atoms, dist) in enumerate(cases):
        print(f"\n--{name} (node {node}, degree {int(G.d[node])}):")
        for j in range(n_filters):
            atom = atoms[:, j]
            #print(f" atom(96) - atom(115) = {atom[96] - atom[115]:+.6e}")
            a = atom / np.max(np.abs(atom))          # normalized to its own max |value|; sign kept
            k_max = np.argmax(np.abs(atom))
            print(f"  Filter {j + 1}: max |value| at node {k_max} (hop {int(dist[k_max])}), "
                  f"normalized value at center = {my_tools.smart_float_format(a[node])}")

            mask = dist <= max_hops
            x = dist[mask] + rng.uniform(-0.15, 0.15, mask.sum())
            ax = axes[r, j]
            ax.scatter(x, a[mask], s=6, alpha=0.5)
            ax.scatter(dist[k_max], a[k_max], s=40, facecolors='none', edgecolors='k')  # the maximum
            ax.axhline(0.0, color='grey', lw=0.5)
            ax.axhline(0.1, color='grey', lw=0.5, ls='--')    # support threshold
            ax.axhline(-0.1, color='grey', lw=0.5, ls='--')
            ax.set_title(f"{name}\nFilter {j + 1}", fontsize=9)
            if r == len(cases) - 1:
                ax.set_xlabel("hop distance from node")
        axes[r, 0].set_ylabel("atom / max|atom|")

    fig.tight_layout()
    report.add_figure(fig,"Adjusted Radial profiles of wavelet atoms")
    plt.show()
    """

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
    print("--- Spectral Case Experiment Configuration ---")
    pprint.pprint(cfg, sort_dicts=False)
    print()
    print("-----------------------------------------------\n")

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
    p_twin_cities = tuple(cfg["coordinates"]["twin_cities"])
    p_northeast_tip = tuple(cfg["coordinates"]["northeast_tip"])

    # ---------------------------------------------
    # 0. Initialize reporting
    # ---------------------------------------------
    report = HTMLReport(title="Spectral Case Experiment Check_1_1, Step_2")

    console_output = StringIO()
    with redirect_stdout(console_output):
        main()
    report.set_console_output(console_output.getvalue())

    # Generate report
    report_dir = Path(__file__).parent / "reports"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = report_dir / f"check_1_1_step_2_{timestamp}.html"

    report.save(report_path)

    print(f"--Report generated: {report_path}")