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

def main():
    # 1. Generate a clean, readable timestamp
    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Print the entire parsed dictionary cleanly
    print("============================================================")
    print(f"Experiment Run: {run_timestamp}")
    print("============================================================")
    print("--- Experiment Configuration Settings ---")
    print(yaml.dump(cfg, sort_keys=False).strip(), flush=True)
    print("============================================================\n")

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

    # ---------------------------------------------
    # 01. Graph Analysis: Basic information about the graph
    # ---------------------------------------------
    print("============================================================")
    print("STEP 01 - Graph Analysis: Basic information about the graph:")
    print("============================================================")

    print(f"  Minnesota graph initialized with {G.N} nodes and {G.Ne} edges.")

    # get and print number of nodes
    G_nodes = G.N
    print("  Number of nodes:", G_nodes)

    # get and print number of edges
    G_edges = G.Ne
    print("  Number of edges:", G_edges)

    # Check if connected
    is_connected = G.is_connected()
    print("  Is the graph connected?", is_connected)

    # Check if directed
    is_directed = G.is_directed()
    print("  Is the graph directed?", is_directed)

    # Edge weights
    unique_weights = np.unique(G.W.data)
    print("  Unique Edge weights:", unique_weights)

    # ---------------------------------------------
    # 02. Graph Analysis: Graph Spectral analysis
    # ---------------------------------------------
    print("\n============================================================")
    print("STEP 02 - Graph Analysis: Graph Spectral analysis:")
    print("============================================================")

    print(f"  Normalized Laplacian matrix computed with shape: {G.L.shape}")
    print(f"  Fourier basis computed with shape: {G.U.shape}")

    # get the Laplacian matrix
    L_normalized = G.L
    #print("  Normalized Laplacian matrix:\n", L_normalized)

    # get eigenvalues and eigenvectors
    eigenvalues = G.e
    eigenvectors = G.U

    # get and print the first 5 eigenvalues
    print("\n  First 5 eigenvalues:\n", eigenvalues[:5])

    # get and print the first 5 eigenvectors
    print("  First 5 eigenvectors:\n", eigenvectors[:, :5])

    # number of zero eigenvalues
    num_zero_eigenvalues = np.sum(np.isclose(eigenvalues, 0))
    print("\n  Number of zero eigenvalues:", num_zero_eigenvalues)

    # obtain min eigenvalue and its corresponding eigenvector
    min_eigenvalue = np.min(eigenvalues)
    min_eigenvector = eigenvectors[:, np.argmin(eigenvalues)]
    print(f"\n  Min eigenvalue: {my_tools.smart_float_format(min_eigenvalue)}")
    print(f"  zero-eigenvector:\n", min_eigenvector)

    # Check if min_eigenvector is constant within numerical tolerance
    is_constant = np.allclose(min_eigenvector, min_eigenvector[0], atol=1e-12)
    print(f"  Zero-eigenvector is constant: {is_constant}")

    # Log whether this behavior matches expectations based on p_normalized_graph
    if p_normalized_graph:
        if not is_constant:
            print(
                "  -- Confirmed: Since p_normalized_graph is True, a non-constant zero-eigenvector (proportional to sqrt(degree)) is expected.")
        else:
            print(
                "  -- Note: Since p_normalized_graph is True, a non-constant vector is normally expected (constant only occurs if the graph is regular).")
    else:
        if is_constant:
            print(
                "  -- Confirmed: Since p_normalized_graph is False (combinatorial), a constant zero-eigenvector is expected.")
        else:
            print(
                "  -- Warning: Since p_normalized_graph is False (combinatorial), a constant zero-eigenvector was expected.")

    # obtain largest eigenvalue and its corresponding eigenvector
    max_eigenvalue = np.max(eigenvalues)
    index_max_eigenvalue = np.argmax(eigenvalues)
    max_eigenvector = eigenvectors[:, index_max_eigenvalue]
    print(f"\n  Max eigenvalue: {my_tools.smart_float_format(max_eigenvalue)}")
    print(f"  Max eigenvector:\n", max_eigenvector)

    # obtain smallest non-zero eigenvalue and its corresponding eigenvector
    nz_idx = np.flatnonzero(eigenvalues > p_tolerance)      # positions in the FULL array
    k = nz_idx[np.argmin(eigenvalues[nz_idx])]      # position of λ₂ in the full array
    lambda_2 = eigenvalues[k]
    u_2 = eigenvectors[:, k]
    abs_u_2 = np.abs(u_2)
    max_abs_u_2 = abs_u_2.max()
    limit_pct_u_2 = np.percentile(abs_u_2, p_pct_saturation)
    ratio_u_2 = max_abs_u_2 / limit_pct_u_2

    print(f"\n  λ₂ (lambda_2) = {my_tools.smart_float_format(lambda_2)} at index {k}")
    print(f"  Corresponding eigenvector u₂ (u_2):", u_2)

    # check np.linalg.norm(G.L @ u_2 - lambda_2 * u_2) is smaller than a tolerance parameter p_residual
    residual = np.linalg.norm(G.L @ u_2 - lambda_2 * u_2)
    if residual < p_residual:
        print(f"  Confirmed u₂ is an eigenvector for λ₂ within tolerance {residual:.2e}.")
    else:
        print(f"  Warning: u₂ is not an eigenvector for λ₂ within the tolerance {residual:.2e}.")

    print("  Residual of the eigenvalue equation for λ₂:", my_tools.smart_float_format(residual))

    # Check orthogonality abs(u_2 @ eigenvectors[:, 0]) < 1e-12
    orthogonality_check = abs(u_2 @ eigenvectors[:, 0])
    if orthogonality_check < 1e-12:
        print(f"  u₂ is orthogonal to the first eigenvector within the tolerance {my_tools.smart_float_format(orthogonality_check)}.")
    else:
        print(f"  u₂ is not orthogonal to the first eigenvector within the tolerance {my_tools.smart_float_format(orthogonality_check)}.")
    print("  Orthogonality check value:", my_tools.smart_float_format(orthogonality_check))

    # Plot second-smallest eigenvector
    fig, axes =  G.plot(u_2, title=f"Smallest non-zero eigenvector (Fiedler vector) (λ = {my_tools.smart_float_format(lambda_2)})", vertex_size=12)
    report.add_figure(fig,f"Smallest non-zero eigenvector (Fiedler vector) (λ = {my_tools.smart_float_format(lambda_2)})")
    plt.show()

    # Plot highest eigenvector
    # Plot with default color limits, which will be asymmetric and may not show the full range of values
    u = max_eigenvector
    abs_u = np.abs(u)
    max_abs = abs_u.max()

    # pct_saturation = 98  # percentile used to clip the color scale
    limit_pct = np.percentile(abs_u, p_pct_saturation)
    n_saturated = int(np.sum(abs_u > limit_pct))  # nodes drawn at full color
    ratio = max_abs / limit_pct

    print("\n--Largest eigenvector analysis:")
    print(f"  max|u| = {my_tools.smart_float_format(max_abs)}")
    print(f"  Number of nodes with |u| > 0.1 max: {np.sum(abs_u > 0.1 * max_abs)}")
    print(f"  Number of nodes with |u| > 0.01 max: {np.sum(abs_u > 0.01 * max_abs)}")
    print(f"  {p_pct_saturation}th percentile of |u| = {my_tools.smart_float_format(limit_pct)}; {n_saturated} nodes saturated")
    print(f"  max|u| / limit = {my_tools.smart_float_format(ratio)}")
    print(f"  max/{p_pct_saturation}th percentile ratio = {my_tools.smart_float_format(ratio)} (should be > 1.0)")

    print(f"\n--Second eigenvector u₂ (λ₂ = {my_tools.smart_float_format(lambda_2)}):")
    print(f"  max|u₂| = {my_tools.smart_float_format(max_abs_u_2)}")
    print(f"  Number of nodes with |u₂| > 0.1 max|u₂|: {np.sum(abs_u_2 > 0.1 * max_abs_u_2)}")
    print(f"  Number of nodes with |u₂| > 0.01 max|u₂|: {np.sum(abs_u_2 > 0.01 * max_abs_u_2)}")
    print(f"  max|u₂| / limit = {my_tools.smart_float_format(ratio_u_2)}")
    print(f"  max/{p_pct_saturation}th percentile ratio for u₂ = {my_tools.smart_float_format(ratio_u_2)} (should be > 1.0)")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    plot_signed(G, u, max_abs,
                f"Largest eigenvector (λ = {my_tools.smart_float_format(max_eigenvalue)})\n"
                f"limits ±max|u| = ±{my_tools.smart_float_format(max_abs)} (core)", axes[0])
    plot_signed(G, u, limit_pct,
                f"Same eigenvector\nlimits ±{p_pct_saturation}th percentile of |u| = ±{my_tools.smart_float_format(limit_pct)} "
                f"(tail; {n_saturated} nodes saturated, max|u|/limit = {my_tools.smart_float_format(ratio)})", axes[1])
    fig.tight_layout()
    report.add_figure(fig, f"Largest eigenvector (λ = {my_tools.smart_float_format(max_eigenvalue)}): core and tail")
    plt.show()

    # ---------------------------------------------
    # 03. Graph Analysis: Analyze Spectrum Symmetry and Energy Localization
    # ---------------------------------------------
    if p_analyze_spectrum_symmetry:
        print("\n============================================================")
        print("STEP 03 - Graph Analysis: Evaluating graph spectrum symmetry and energy localization:")
        print(f"--- Spectrum symmetry is analyzed by comparing each eigenvalue λᵢ with its reflected value 2 - λᵢ.")
        print("============================================================")

        # evaluate spectrum symmetry by checking if each eigenvalue is approximately equal to 2 - λ
        # compare each eigenvalue with the reflected value 2 - λᵢ, and put results in a difference array
        reflected_eigenvalues = np.sort(2 - eigenvalues)
        difference_array = np.abs(eigenvalues - reflected_eigenvalues)
        # find the maximum and mean of the difference array
        max_difference = np.max(difference_array)
        mean_difference = np.mean(difference_array)
        print("  Maximum symmetry difference:", my_tools.smart_float_format(max_difference))
        print("  Mean symmetry difference:", my_tools.smart_float_format(mean_difference))

        # measure how many nodes carry meaningful magnitude
        meaningful_magnitude = np.sum(np.abs(eigenvectors[:, 0]) > p_meaningful_magnitude_threshold)
        print("  Number of nodes with meaningful magnitude:", meaningful_magnitude)
        # compare with second smallest eigenvector
        meaningful_magnitude_u2 = np.sum(np.abs(u_2) > p_meaningful_magnitude_threshold)
        print("  Number of nodes with meaningful magnitude in second smallest eigenvector:", meaningful_magnitude_u2)

        # measure energy localization, wiht energy conentration in top components
        energy_concentration = np.sum(np.abs(eigenvectors[:, 0])**2)
        print("  Energy concentration of the first eigenvector:", my_tools.smart_float_format(energy_concentration))
        # compare with second smallest eigenvector
        energy_concentration_u2 = np.sum(np.abs(u_2)**2)
        print("  Energy concentration of the second smallest eigenvector:", my_tools.smart_float_format(energy_concentration_u2))

        # Get the top 20 nodes energy contribution to total signal energy
        # With this value we want to understand if the top of the spectrumis spread over the whole graph
        # or concentrated in a few nodes
        per_node_energy = np.sort(abs_u**2)[::-1]
        top20 = per_node_energy[:20].sum()
        total_energy = per_node_energy.sum()
        print("  Top 20 nodes energy fraction:", my_tools.smart_float_format(top20 / total_energy * 100), "%")

        # obtain same top 20 for the second smallest eigenvector
        per_node_energy_u2 = np.sort(abs_u_2**2)[::-1]
        top20_u2 = per_node_energy_u2[:20].sum()
        total_energy_u2 = per_node_energy_u2.sum()
        print("  Top 20 nodes energy fraction for second smallest eigenvector:", my_tools.smart_float_format(top20_u2 / total_energy_u2 * 100), "%")

        # plot the eigenvalues histogram
        plt.figure(figsize=(10, 6))
        plt.hist(eigenvalues, bins=30, color='skyblue', edgecolor='black')
        plt.title('Histogram of Eigenvalues')
        plt.xlabel('Eigenvalue')
        plt.ylabel('Frequency')
        plt.grid()
        report.add_figure(plt.gcf(),"Histogram of Eigenvalues")
        plt.show()
    else:
        print("\n============================================================")
        print("SKIP STEP 03 - Graph Analysis: Evaluating graph spectrum symmetry and energy localization:")
        print("============================================================")

    # ---------------------------------------------
    # 04. Graph Analysis: Analyze multiplicity of lambda = 1
    # ---------------------------------------------
    if p_analyze_lambda_1_multiplicity:
        print("\n============================================================")
        print("STEP 04 - Graph Analysis: Analyze multiplicity of lambda = 1:")
        print("============================================================")

        # Check the multiplicity of the eigenvalue of lambda=1
        multiplicity = np.sum(np.abs(eigenvalues - 1) < p_multiplicity_tolerance)
        print("  Multiplicity of lambda = 1:", multiplicity)
    else:
        print("\n============================================================")
        print("SKIP STEP 04 - Graph Analysis: Analyze multiplicity of lambda = 1:")
        print("============================================================")

    # ---------------------------------------------
    # 05. Graph Analysis: Distribution of degrees
    # ---------------------------------------------
    if p_analyze_degree_distribution:
        print("\n============================================================")
        print("STEP 05 - Graph Analysis: Distribution of node degrees:")
        print("============================================================")

        # Count the number of nodes with degree 1
        # degree_1_nodes = np.sum(G.d == 1)
        #print("  Number of nodes with degree 1:", degree_1_nodes)

        degree_distribution = np.bincount(G.d.astype(int))
        print("  Degree distribution (degree: count):")
        for i, count in enumerate(degree_distribution):
            if count > 0:
                print(f"  {i}: {count}")

        # degree-2 nodes act as links instead of intersections
        # chains of degree-2 act as paths, which may shape the eigenvectors
        # create subgraph with only degree-2 nodes
        G_deg2 = G.subgraph(G.d == 2)

        # Obtain number of connected components in the subgraph
        num_connected_components, component_labels = connected_components(
            csgraph=G_deg2.W,
            directed=False,
            return_labels=True
        )
        print(f"\n  Number of connected components in the subgraph of degree-2 nodes: {num_connected_components}")

        # Obtain distribution of connected component sizes
        component_sizes = np.bincount(component_labels)

        # compute min, max and average
        min_size = np.min(component_sizes)
        max_size = np.max(component_sizes)
        avg_size = np.mean(component_sizes)
        med_size = np.median(component_sizes)

        print(f"  Min component size: {min_size}")
        print(f"  Max component size: {max_size}")
        print(f"  Average component size: {my_tools.smart_float_format(avg_size)}")
        print(f"  Median component size: {my_tools.smart_float_format(med_size)}")

        # Compute number of isolated degree-2 nodes
        # Meaining both of their neighbors have degree different from 2
        num_isolated = np.sum(component_sizes == 1)
        print(f"  Number of isolated degree-2 nodes: {num_isolated}")

        # Plot only nodes with degree equals 2
        # force baseline to be really small to avoid overlapping with the nodes of degree 2
        G.plotting['cmap'] = 'coolwarm'
        G.plotting['vertex_size'] = 2

        node_size = np.where(G.d == 2, 2.0, 0.0)
        node_colors = (G.d == 2).astype(int)  # Color nodes with degree 2 differently

        fig, axes = G.plot(vertex_size=node_size,
                           vertex_color=node_colors,
                           colorbar=False,
                           title='Nodes with degree 2 highlighted')
        report.add_figure(fig,"Nodes with degree 2 highlighted")
        plt.show()
    else:
        print("============================================================")
        print("SKIP STEP 05 - Graph Analysis: Distribution of node degrees:")
        print("============================================================")


    """
    # ---------------------------------------------
    # 06. Empty Section
    # ---------------------------------------------
    print("============================================================")
    print("STEP 06 - Placeholder for future analysis or experiments.")
    print("============================================================")
    print("STEP 06 - Empty Section: Placeholder for future analysis or experiments.")

    # ---------------------------------------------
    # 07. Wavelet Analysis: Create Wavelet Filter Bank
    # ---------------------------------------------
    #p_Nf = 6            # 1 low-pass + (Nf - 1) band-pass filters
    #lpfactor = 20     # lmin = lmax / lpfactor (PyGSP default)
    #normalize = False #True #False  # band-pass multiplied by sqrt(s) in the spectral domain

    print("============================================================")
    print("STEP 07 - Wavelet analysis: Create Wavelet Filter Bank:")
    print("============================================================")

    print("--Creating Wavelet filter bank with the following parameters:")
    print(f"  Number of filters (Nf): {p_Nf}")
    print(f"  Low-pass factor (lpfactor): {p_lpfactor}")
    print(f"  Normalize: {p_normalize}")

    # lmax and lmin are used to compute the scales of the wavelet filter bank.
    # lmax is the maximum eigenvalue of the graph Laplacian, and lmin is a design parameter (lmax / lpfactor).
    # both are used internally to compute the scales of the wavelet filter bank.
    # Obtain lmax which is the maximum eigenvalue of the graph Laplacian in the wavelet filter bank design
    lmax = np.max(eigenvalues)
    lmin = lmax / p_lpfactor
    print(f"\n  Maximum eigenvalue used in the Wavelet filter bank: {lmax}")
    print(f"  Minimum eigenvalue used in the Wavelet filter bank: {lmin}")
    print(f"\n  Compare G.lmax with the maximum eigenvalue of the graph:")
    print("  G.lmax:", G.lmax, "| max eigenvalue:", lmax, "| equal:", np.isclose(G.lmax, lmax))

    print(f"\n  {p_wavelet_type} Wavelet filter bank created with {p_Nf} filters, lpfactor={p_lpfactor}, normalize={p_normalize}.")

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
        new_labels = ["Low-pass (s = -)"]  # El filtre 0 és el pas-baix

        # Add the description with the scale for each of the pure wavelets
        for i, scale in enumerate(wavelet_filter.scales):
            new_labels.append(f"Wavelet {i + 1} (s = {scale:.4f})")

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
            name, scale_str = f"Wavelet {idx}", f"{wavelet_filter.scales[idx - 1]:.4f}"
        print(f"  | {name:<11} | {scale_str:<11} | {peak_lambda:<14.5f} | {peak_value:<13.5f} | {response_at_1:<12.5f} | {('yes' if at_edge else 'no'):<5} |")

    # ---------------------------------------------
    # 08. Wavelet Analysis: Wavelet frames and frames bounds
    # ---------------------------------------------
    print("============================================================")
    print("STEP 08 - Wavelet Analysis: Wavelet frames and frames bounds:")
    print("---As per Hammond Theorem 5.6, the wavelet filter bank should form a frame, and we can compute the frame bounds A and B.")
    print("============================================================")

    responses = wavelet_filter.evaluate(G.e)  # evaluate at the eigenvalues of the graph
    # compute the sum of squares of the responses for each eigenvalue
    G_lambda = np.sum(np.abs(responses)**2, axis=0)

    # Calculate A and B for the frame bounds
    A = np.min(G_lambda)
    B = np.max(G_lambda)

    print(f"  Frame bounds: A = {A:.5f}, B = {B:.5f}")
    # Check Frame ratio B/A
    print(f"  Frame ratio B/A: {B/A:.5f}")

    # Obtain eigenvalues for A and B
    eigenvalues_A = G.e[np.argmin(G_lambda)]
    eigenvalues_B = G.e[np.argmax(G_lambda)]
    print(f"  Eigenvalue for A: {eigenvalues_A:.5f}")
    print(f"  Eigenvalue for B: {eigenvalues_B:.5f}")

    # ---------------------------------------------
    # 09. Random Signal: Create random signal and analyze its wavelet transform
    # ---------------------------------------------
    print("============================================================")
    print("STEP 09 - Random Signal: Create random signal and analyze its wavelet transform:")
    print("============================================================")

    print(f"--Random signal will {('be smoothed' if p_smooth_signal else 'not be smoothed')}")
    # Create a random signal on the graph
    if p_smooth_signal: #

        np.random.seed(42)  # For reproducibility
        # Generate a random signal on the graph with values between 0 and 0.3
        f = np.random.rand(G.N) * p_upper_limit_random_signal

        # Compute signal total energy in the vertex domain
        spatial_energy_f = np.sum(np.abs(f)**2)
        print(f"\n  Random signal shape: {f.shape}")
        print(f"  Random signal minimum value: {np.min(f):.5f}")
        print(f"  Random signal maximum value: {np.max(f):.5f}")
        print(f"  Random signal mean value: {np.mean(f):.5f}")
        print(f"  Random signal spatial energy: {spatial_energy_f:.5f}")

        print(f"\n  First 20 elements of the random signal:\n {f[:20]}")

        print("\n--Applying a low-pass filter to smooth the random signal:")
        # Apply a low-pass filter to smooth the random signal
        low_pass_filter = filters.Heat(G, scale=20)  # scale is a smoothing parameter
        f = low_pass_filter.filter(f, method='exact')
        spatial_energy_f = np.sum(np.abs(f) ** 2)
        print(f"  Smoothed signal shape: {f.shape}")
        print(f"  Smoothed signal minimum value: {np.min(f):.5f}")
        print(f"  Smoothed signal maximum value: {np.max(f):.5f}")
        print(f"  Smoothed signal mean value: {np.mean(f):.5f}")
        print(f"  Smoothed signal spatial energy: {spatial_energy_f:.5f}")

        print(f"\n  First 20 elements of the smoothed signal: {f[:20]}")

        # Apply a low-pass filter to smooth the random signal
    else:
        np.random.seed(42)  # For reproducibility
        f = np.random.randn(G.N)

        spatial_energy_f = np.sum(np.abs(f)**2)
        print(f"\n  Random signal shape: {f.shape}")
        print(f"  Random signal minimum value: {np.min(f):.5f}")
        print(f"  Random signal maximum value: {np.max(f):.5f}")
        print(f"  Random signal mean value: {np.mean(f):.5f}")
        print(f"  Random signal spatial energy: {spatial_energy_f:.5f}")

        print(f"\n  First 20 elements of the random signal:\n {f[:20]}")

    # Filter the random signal using the wavelet filter bank
    print(f"\n--Filtering the random signal using the wavelet filter bank:")
    filtered_f = wavelet_filter.filter(f, method='exact')  # Use 'exact' method for accurate filtering)
    print(f"  Wavelet coefficients shape: {filtered_f.shape}")

    # Total energy in the vertex domain
    spatial_energy_filtered_f = np.sum(np.abs(filtered_f)**2)
    print(f"  Filtered signal spatial energy: {spatial_energy_filtered_f:.5f}")

    f_hat = G.U.T @ f  # Graph Fourier transform of the signal
    responses = wavelet_filter.evaluate(G.e)  # Evaluate the filter bank at the eigenvalues

    # Combined spectral response
    G_lambda = np.sum(np.abs(responses)**2, axis=0)

    # Total energy in spectral domain
    spectral_energy_filtered_f = np.sum(np.abs(f_hat)**2 * G_lambda)

    print(f"  Filtered signal total energy in spectral domain: {spectral_energy_filtered_f:.5f}")
    print(f"  Filtered signal total energy in spatial domain: {spatial_energy_filtered_f:.5f}")
    print(f"  Energy difference (spectral - spatial): {spectral_energy_filtered_f - spatial_energy_filtered_f:.5e}")

    # one more check: divide filtered signal energy by original f energy
    print(f"  Ratio of filtered energy to original energy: {spatial_energy_filtered_f / spatial_energy_f:.5f}")

    # Mean of G_lambda
    mean_G_lambda = np.mean(G_lambda)
    print(f"  Mean of G_lambda: {mean_G_lambda:.5f}")

    # ---------------------------------------------
    # 10. Atom analysis: visualize the wavelet atoms in the vertex domain
    # ---------------------------------------------
    print("============================================================")
    print("STEP 10: Atom analysis: visualizing the wavelet atoms in the vertex domain:")
    print("============================================================")

    # select two nodes from Minnesota graph. Node 1 in the twin cities area, and node 2 in the northeast tail of the graph
    def nearest_node(G, target):
        distances = np.linalg.norm(G.coords - target, axis=1)
        node = np.argmin(distances)
        return node, G.coords[node], distances[node]

    # Target coordinates: (longitude, latitude)
    twin_cities = p_twin_cities
    northeast_tip = p_northeast_tip

    node_tc, coords_tc, dist_tc = nearest_node(G, twin_cities)
    node_ne, coords_ne, dist_ne = nearest_node(G, northeast_tip)

    print(f"  Twin Cities node: {node_tc}, coordinates: {coords_tc}")
    print(f"  Northeast node: {node_ne}, coordinates: {coords_ne}")

    # build delta signals for the two nodes
    delta_tc = np.zeros(G.N)
    delta_tc[node_tc] = 1.0

    delta_ne = np.zeros(G.N)
    delta_ne[node_ne] = 1.0

    # filter delta with the wavelet filter bank
    atoms_tc = wavelet_filter.filter(delta_tc, method='exact')
    atoms_ne = wavelet_filter.filter(delta_ne, method='exact')

    # Plot atoms for twin cities node
    n_filters = atoms_tc.shape[1]

    # Symmetric color limits
    vmax = np.max(np.abs(atoms_tc))
    vmin = -vmax

    fig, axes = plt.subplots(
        1, n_filters,
        figsize=(5 * n_filters, 5)
    )

    for j, ax in enumerate(axes):
        G.plot_signal(
            atoms_tc[:, j],
            ax=ax,
            colorbar=False,
            limits=(vmin, vmax)
        )
        ax.set_title(f"Filter {j + 1}")

    # Shared colorbar
    sm = plt.cm.ScalarMappable(
        cmap="viridis",
        norm=plt.Normalize(vmin=vmin, vmax=vmax)
    )
    sm.set_array([])

    fig.colorbar(
        sm,
        ax=axes,
        location="right",
        shrink=0.7,
        pad=0.02
    )

    fig.suptitle(
        f"Graph wavelet atoms - Twin Cities (Node {node_tc})",
        fontsize=14
    )
    report.add_figure(fig,f"Graph wavelet atoms - Twin Cities (Node {node_tc})")
    plt.show()

    # Plot atoms for northeast node
    n_filters = atoms_ne.shape[1]

    fig, axes = plt.subplots(
        1, n_filters,
        figsize=(5 * n_filters, 5)
    )

    for j, ax in enumerate(axes):
        G.plot_signal(
            atoms_ne[:, j],
            ax=ax,
            colorbar=False,
            limits=(vmin, vmax)
        )
        ax.set_title(f"NE - Filter {j + 1}")

    sm = plt.cm.ScalarMappable(
        cmap="viridis",
        norm=plt.Normalize(vmin=vmin, vmax=vmax)
    )
    sm.set_array([])

    fig.colorbar(
        sm,
        ax=axes,
        location="right",
        shrink=0.7,
        pad=0.02
    )

    fig.suptitle(
        f"Graph wavelet atoms - Northeast (Node {node_ne})",
        fontsize=14
    )
    report.add_figure(fig,f"Graph wavelet atoms - Northeast (Node {node_ne})")
    plt.show()

    # ---------------------------------------------
    # 11. Atom analysis: Calculate the effective support for each atom and compare with the theoretical support
    # A node is inside the support of an atom if its absolute value is greater than a small threshold (0.1)
    # ---------------------------------------------
    print("============================================================")
    print("STEP 11: Atom Analysis: Calculating the effective support for each atom:")
    print("---A node is inside the effective support of an atom if its absolute value is greater than a small threshold (0.1)")
    print("============================================================")

    def effective_support(atom, threshold=0.1):
        max_value = np.max(np.abs(atom))

        support = np.where(
            np.abs(atom) > threshold * max_value
        )[0]

        return support

    # Calculate the support for each atom
    for i in range(n_filters):
        support_tc = len(effective_support(atoms_tc[:, i]))
        support_ne = len(effective_support(atoms_ne[:, i]))
        print(f"  Filter {i + 1}: Twin Cities support = {support_tc}, Northeast support = {support_ne}")

    # ---------------------------------------------
    # 12. Atom Analysis: Calculate hop radius and where its maximum lies
    # ---------------------------------------------
    print("============================================================")
    print("STEP 12: Atom Analysis: Calculate hop radius and where its maximum lies")
    print("---The hop radius is the maximum hop distance from the center node to any node in the effective support of the atom.")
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
    print(f"\n--Hop radius for Twin Cities node ({node_tc}):")
    threshold = 0.1

    for j in range(atoms_tc.shape[1]):

        radius, support, distances = atom_hop_radius(
            G,
            atoms_tc[:, j],
            node_tc,
            threshold
        )

        print(
            f"Filter {j + 1}: "
            f"Support = {len(support)} nodes, "
            f"Hop radius = {radius}"
        )

    # Appy to each atom for Northeast node
    print(f"\n--Hop radius for Northeast node ({node_ne}):")
    for j in range(atoms_ne.shape[1]):

        radius, support, distances = atom_hop_radius(
            G,
            atoms_ne[:, j],
            node_ne,
            threshold
        )

        print(
            f"Filter {j + 1}: "
            f"Support = {len(support)} nodes, "
            f"Hop radius = {radius}"
        )

    # ---------------------------------------------
    # 13. Atom Analysis: Radial profile of each atom
    # ---------------------------------------------
    print("============================================================")
    print("STEP 13: Atom Analysis: Radial profiles:")
    print("============================================================")

    def hop_distances(G, center_node):
        ###Hop distance from center_node to every node (unweighted shortest path).
        return shortest_path(G.W, directed=False, indices=center_node, unweighted=True)

    dist_tc = hop_distances(G, node_tc)
    dist_ne = hop_distances(G, node_ne)

    cases = [("Twin Cities", node_tc, atoms_tc, dist_tc),
             ("Northeast", node_ne, atoms_ne, dist_ne)]

    max_hops = 25
    rng = np.random.default_rng(0)  # horizontal jitter only, for visibility

    fig, axes = plt.subplots(len(cases), n_filters, figsize=(3.2 * n_filters, 6),
                             sharex=True, sharey=True)

    for r, (name, node, atoms, dist) in enumerate(cases):
        print(f"\n{name} (node {node}, degree {int(G.d[node])}):")
        for j in range(n_filters):
            atom = atoms[:, j]
            a = atom / np.max(np.abs(atom))          # normalized to its own max |value|; sign kept
            k_max = np.argmax(np.abs(atom))
            print(f"  Filter {j + 1}: max |value| at node {k_max} (hop {int(dist[k_max])}), "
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
    # 14. Atom Analysis: Degrees and zero-sum check
    # ---------------------------------------------
    print("============================================================")
    print("STEP 14: Atom Analysis: Degrees and zero-sum checks:")
    print("============================================================")
    # degree of node 1435 and node 96
    print(f"  Degree of Twin Cities node {node_tc}: {int(G.d[node_tc])}")
    print(f"  Degree of Northeast node {node_ne}: {int(G.d[node_ne])}")

    # degree og hte node at each Twin Cities and Northeast atom's maximum
    for r, (name, node, atoms, dist) in enumerate(cases):
        print(f"\n--Degrees of nodes at maximum of each atom for {name}:")
        for j in range(n_filters):
            atom = atoms[:, j]
            k_max = np.argmax(np.abs(atom))
            print(f"  Filter {j + 1}: max |value| at node {k_max} (degree {int(G.d[k_max])}), value = {atom[k_max]:+.3f}")

    # perform zero-sum check
    # Σₖ √dₖ·atomₖ for each filter
    print(f"\n--Zero-sum check for each filter:")

    # Degree vector
    degrees = np.asarray(G.dw).flatten()

    def zero_sum_check(atoms, degrees):

        for j in range(atoms.shape[1]):
            atom = atoms[:, j]
            # Degree-weighted sum
            weighted_sum = np.sum(np.sqrt(degrees) * atom)
            print(
                f"  Filter {j + 1}: "
                f"Weighted sum = {weighted_sum:.12e}"
            )

    print("\n--Zero-sum check for Twin Cities")
    zero_sum_check(atoms_tc, degrees)

    print("\n--Zero-sum check for Northeast")
    zero_sum_check(atoms_ne, degrees)


    # ---------------------------------------------
    # 15. Atom Analysis: Adjust Radial profiles
    # multiply signal by D^(-1/2) and redo radial profile analysis
    # goal is to ensure the maximum of the atom is at the center node
    # ---------------------------------------------
    print("============================================================")
    print("STEP 15: Atom Analysis: Adjust Radial profiles:")
    print("============================================================")

    def hop_distances(G, center_node):
        ###Hop distance from center_node to every node (unweighted shortest path).
        return shortest_path(G.W, directed=False, indices=center_node, unweighted=True)

    dist_tc = hop_distances(G, node_tc)
    dist_ne = hop_distances(G, node_ne)

    atoms_x_tc = atoms_tc / np.sqrt(G.d)[:, None]
    atoms_x_ne = atoms_ne / np.sqrt(G.d)[:, None]

    cases = [("Twin Cities", node_tc, atoms_x_tc, dist_tc),
             ("Northeast", node_ne, atoms_x_ne, dist_ne)]

    max_hops = 25
    rng = np.random.default_rng(0)  # horizontal jitter only, for visibility

    fig, axes = plt.subplots(len(cases), n_filters, figsize=(3.2 * n_filters, 6),
                             sharex=True, sharey=True)

    for r, (name, node, atoms, dist) in enumerate(cases):
        print(f"{name} (node {node}, degree {int(G.d[node])}):")
        for j in range(n_filters):
            atom = atoms[:, j]
            #print(f" atom(96) - atom(115) = {atom[96] - atom[115]:+.6e}")
            a = atom / np.max(np.abs(atom))          # normalized to its own max |value|; sign kept
            k_max = np.argmax(np.abs(atom))
            print(f"  Filter {j + 1}: max |value| at node {k_max} (hop {int(dist[k_max])}), "
                  f"normalized value at center = {a[node]:+.6e}")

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
    report = HTMLReport(title="Spectral Case Experiment Check_1_1, Step_1")

    console_output = StringIO()
    with redirect_stdout(console_output):
        main()
    report.set_console_output(console_output.getvalue())

    # Generate report
    report_dir = Path(__file__).parent / "reports"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = report_dir / f"check_1_1_step_1_{timestamp}.html"

    report.save(report_path)

    print(f"--Report generated: {report_path}")