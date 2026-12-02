"""Diagnose the graph structure and Laplacian spectrum of the Minnesota graph.

This experiment loads ``spectral_case_config.yaml``, builds the configured
PyGSP graph, and computes the Laplacian Fourier basis. It reports basic graph
properties, selected eigenpairs, spectrum symmetry, degree distributions, and
degree-two node structure.

Run this file from ``04_experiments/01_graph_fundamentals`` so the relative
YAML configuration path resolves correctly. Console diagnostics are captured
and written to a timestamped HTML report under ``reports``.

Configuration
--------------
``spectral_case_config.yaml`` controls the Laplacian type and optional
diagnostic sections:

* ``graph.graph_name``: PyGSP graph class to construct.
* ``graph.normalized_graph``: choose normalized or combinatorial Laplacian.
* ``spectral_analysis.tolerance``: cutoff for non-zero eigenvalues.
* ``spectral_analysis.residual``: residual tolerance for eigenvector checks.
* ``spectral_analysis.pct_saturation``: percentile used for colour limits.
* The ``analyze_*`` flags: enable or disable individual diagnostic sections.

Outputs
-------
The script prints the experiment configuration and diagnostics, displays
Matplotlib figures, and writes
``check_1_1_step_1_<timestamp>.html`` in the ``reports`` directory.
"""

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
    """Plot a graph signal with symmetric signed colour limits.

    Parameters
    ----------
    G : pygsp.graphs.Graph
        Graph used to position and draw vertices.
    signal : numpy.ndarray
        Scalar value associated with each vertex.
    limit : float
        Absolute colour limit; the displayed range is ``[-limit, limit]``.
    title : str
        Figure title.
    ax : matplotlib.axes.Axes
        Axes on which to draw the graph.
    vertex_size : float, optional
        Marker size for graph vertices.
    cmap : str, optional
        Diverging Matplotlib colormap.

    Returns
    -------
    matplotlib.collections.PathCollection
        The collection containing the vertex scatter markers.
    """
    G.plot(signal, limits=(-limit, limit), colorbar=True, title=title,
           vertex_size=vertex_size, ax=ax)
    scatter = next(c for c in ax.collections if isinstance(c, PathCollection))
    scatter.set_cmap(cmap)
    scatter.set_clim(-limit, limit)
    return scatter

def main():
    """Run the configured graph and spectral diagnostics.

    This function relies on module-level configuration variables and a global
    ``report`` object initialized in ``if __name__ == "__main__"``.
    """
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
    report.add_figure(fig,f"Step 02 -- Smallest non-zero eigenvector (Fiedler vector) (λ = {my_tools.smart_float_format(lambda_2)})")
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
    report.add_figure(fig, f"Step 02 -- Largest eigenvector (λ = {my_tools.smart_float_format(max_eigenvalue)}): core and tail")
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
        report.add_figure(plt.gcf(),"Step 03 - Histogram of Eigenvalues")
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
                print(f"  {i}: {count:>5} --- {count / G.N * 100:>6.2f}% of nodes")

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
        report.add_figure(fig,"Step 05 - Nodes with degree 2 highlighted")
        plt.show()
    else:
        print("============================================================")
        print("SKIP STEP 05 - Graph Analysis: Distribution of node degrees:")
        print("============================================================")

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
    report = HTMLReport(title="Spectral Case Experiment Check_1_1, Step_1: Graph and spectrum")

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