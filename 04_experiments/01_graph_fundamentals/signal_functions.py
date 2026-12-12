# signal_functions.py
import general_functions
import numpy as np

from scipy import sparse
import matplotlib.pyplot as plt
from pygsp import graphs, filters, plotting, utils

# ----------------------------------------------------------
# Create signal
# ----------------------------------------------------------
def create_signal(G, signal_type, smooth_signal, upper_limit_random_signal,random_seed, report):

    print(f"\n--Creating an input signal of type '{signal_type}' on the graph with {G.N} nodes:")
    if signal_type in ["background", "events"] and smooth_signal:
        print(f"  Signal will be smoothed with Heat filter")
    else:
        print(f"  Signal will not be smoothed")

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
    general_functions.print_signal_metrics(G, input_x, "Raw input x-signal", spatial_energy_input_x, print_node_values=True)

    # 2. Apply correction to the random signal by multiplying it by the square root of the degree of each node
    input_y = input_x.copy()
    input_y *= np.sqrt(G.dw)
    # Compute y-signal total energy in the vertex domain
    spatial_energy_input_y = np.sum(np.abs(input_y) ** 2)
    # Print y-signal metrics
    general_functions.print_signal_metrics(G, input_y, "Degree-corrected input y-signal (y = D^{1/2}x)", spatial_energy_input_y, print_node_values=True)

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
    general_functions.print_signal_metrics(G, smooth_y, "Output smoothed y-signal ( h(L_n)y )", spatial_energy_smooth_y, print_node_values=True)
    smooth_x = smooth_y.copy()
    smooth_x /= np.sqrt(G.dw)
    spatial_energy_smooth_x = np.sum(np.abs(smooth_x) ** 2)
    # Print corrected output signal metrics
    general_functions.print_signal_metrics(G, smooth_x, "Output smoothed x-signal ( D^{-1/2}h(L_n)y )", spatial_energy_smooth_x, print_node_values=True)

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
    print(f"  min(f) = {general_functions.smart_float_format(rescale_min)}")
    print(f"  max(f) = {general_functions.smart_float_format(rescale_max)}")

    rescaled_smooth_x = (
            0.3 * (smooth_x - rescale_min) / (rescale_max - rescale_min)
    )

    spatial_energy_rescaled_smooth_x = np.sum(np.abs(rescaled_smooth_x) ** 2)

    # Print rescaled corrected output signal metrics
    general_functions.print_signal_metrics(G, rescaled_smooth_x, "Rescaled output x-signal using min-max", spatial_energy_rescaled_smooth_x,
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


#---------------------------------------------------------------------------
# Obtain the energy spectrum of the input signal and plot it
#---------------------------------------------------------------------------
def obtain_signal_energy_spectrum(G, signal_type, input_x, report):

    # Apply input signal correction
    input_y = input_x.copy()
    input_y *= np.sqrt(G.dw)

    # Compute the Fourier transform of the input signal using PyGSP
    input_y_hat = G.U.T @ input_y

    # Compute the energy spectrum of the input signal
    E = np.abs(input_y_hat) ** 2      # energy per eigenvalue, ŷ_ℓ²

    # Add Parseval's theorem check: total energy in the vertex domain should equal total energy in the spectral domain
    eigenvalues = G.e
    lam = eigenvalues
    # Compute the Rayleigh quotient for the input signal: Σλŷ²/Σŷ² for λ>0

    lam_gt_0 = np.sum(lam[1:] * E[1:]) / np.sum(E[1:])

    vertex_energy = np.sum(input_y**2)
    spectral_energy = E.sum()

    f0 = E[0] / E.sum()                                 # f0 = energy_spectrum[0] / spectral_energy
    lam_plus = np.sum(G.e[1:] * E[1:]) / np.sum(E[1:])  # Rayleigh quotient for λ>0
    R = np.sum(G.e * E) / np.sum(E)                       # Rayleigh quotient for the whole spectrum
    check_4 = (1 - f0) * lam_plus - R

    print(f"--Parseval's energy conservation theorem check:")
    print(f"  (Total energy in the vertex domain (Σy²) equals sum of squared spectral coefficients (Σŷ²) => (Σy²=Σŷ²))")
    print(f"  Total vertex energy Σy² (=Σd·x²): {vertex_energy:.5f}")
    print(f"  Total spectral energy Σŷ²: {spectral_energy:.5f}")
    print(f"  Parseval check Σy² − Σŷ²: {vertex_energy - spectral_energy:.3e}")
    print(f"\n--Signal energy distribution:")
    print(f"  Energy at λ = 0: {E[0]:.5f}")
    print(f"  Fraction of Energy at λ = 0 (f₀): {f0 * 100:.3f} %")
    print(f"  Energy for λ > 0: {E[1:].sum():.5f}")
    print(f"  Fraction of Energy for λ > 0: {(E[1:].sum() / E.sum()) * 100:.3f} %")
    print(f"\n--Rayleigh quotient:")
    print(f"  1. R, whole spectrum:            Σλŷ² / Σŷ²                      : {R:.6g}")
    if 1-f0 < 1e-12:
        print(r"  2. λ̄₊, above λ = 0 only:         Σ_{lam[1:]} λŷ² / Σ_{lam[1:]} ŷ²        : undefined (f₀ ≈ 1, no energy above λ = 0)")
    else:
        print(r"  2. λ̄₊, above λ = 0 only:         Σ_{λ>0} λŷ² / Σ_{λ>0} ŷ²        : ",f"{lam_plus:.6g}")

    # Rayleigh quotient for the background signal calculated as xᵀLx/xᵀDx
    D_sparse = sparse.diags(G.dw)
    L_comb = D_sparse - G.W
    R_on_x = (input_x.T @ L_comb @ input_x) / (input_x.T @ D_sparse @ input_x)
    print(f"  3. Sanity check, vertex domain:   xᵀLx / xᵀDx  (L = D − A)       : {R_on_x:.6g}")
    print(f"     Difference 3 − 1 (expect round-off)                           : {R_on_x -  R:.6g}")
    print(f"  4. Check (1 − f₀)·λ̄₊ − R (expect round-off)                      : {check_4:.6g}")

    # Plot the energy spectrum and cumulative energy percentage
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.semilogy(
        eigenvalues,
        E,
        marker='o',
        markersize=2,
        linestyle='',
        label='Energy spectrum'
    )

    ax2 = ax.twinx()

    cumulative_energy_pct = np.cumsum(E) / np.sum(E) * 100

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
    filtered_energy_spectrum = E[1:]

    ax.semilogy(
        filtered_eigenvalues,
        filtered_energy_spectrum,
        marker='o',
        markersize=2,
        linestyle='',
        label='Energy spectrum'
    )

    ax2 = ax.twinx()

    filtered_cummulative_energy_pct = 100 * np.cumsum(E[1:]) / np.sum(E[1:])

    ax2.plot(
        filtered_eigenvalues,
        filtered_cummulative_energy_pct,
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

    return E


#---------------------------------------------------------------------------
# Get Rayleigh quotient for the input signal
#---------------------------------------------------------------------------
def get_r_from_signal(G, input_x):

    # Apply input signal correction
    input_y = input_x.copy()
    input_y *= np.sqrt(G.dw)

    # Compute the Fourier transform of the input signal using PyGSP
    input_y_hat = G.U.T @ input_y

    # Compute the energy spectrum and energy of the input signal
    energy_spectrum = np.abs(input_y_hat) ** 2
    spectral_energy = energy_spectrum.sum()

    background_r = np.sum(G.e * energy_spectrum) / spectral_energy

    return background_r


#---------------------------------------------------------------------------
# Smoothness analysis of the input signal with reshuffles
#---------------------------------------------------------------------------
def smoothness_analysis(G, input_x, random_seed, report, num_reshuffles=1000):
    print(f"\n--Smoothness analysis of the input signal with {num_reshuffles} reshuffles, ")
    print(f"  and reshuffle seed {random_seed}:")

    # 1. Obtain the Rayleigh quotient for the background input signal
    background_r = get_r_from_signal(G, input_x)

    # 2. Reshuffle signal 1,000 times and get the Rayleigh quotient for each reshuffled signal
    reshuffled_r_values = []
    reshuffled_energy = []
    rng = np.random.default_rng(random_seed)

    for i in range(num_reshuffles):
        # reshuffle the input signal using a random permutation of the indices
        reshuffled_x = rng.permutation(input_x)

        # Store reshuffled energy for sanity check
        reshuffled_energy.append(np.sum(reshuffled_x ** 2))

        # get and store reshuffled Rayleigh quotient
        reshuffled_r = get_r_from_signal(G, reshuffled_x)
        reshuffled_r_values.append(reshuffled_r)

    # convert reshuffled_r_values to a numpy array for easier analysis
    reshuffled_r_values = np.array(reshuffled_r_values)

    # Print the background Rayleigh quotient
    print(f"\n  Background Rayleigh quotient (average λ) for the signal Σλŷ²/Σŷ²: {background_r:.6g}")

    # Print minimum, meidna, and maximum of the reshuffled Rayleigh quotients
    print(f"  Min. Reshuffled Rayleigh quotients : {reshuffled_r_values.min():.6g}")
    print(f"  Max. Reshuffled Rayleigh quotients : {reshuffled_r_values.max():.6g}")
    print(f"  Median Reshuffled Rayleigh quotients : {np.median(reshuffled_r_values):.6g}")

    # how many reshuffled Rayleigh quotients are less than the background Rayleigh quotient
    count_less_than_background = np.sum(reshuffled_r_values < background_r)
    print(f"  Number of reshuffled Rayleigh quotients less than the background Rayleigh quotient: {count_less_than_background} out of 1000")

    # Perform sanity check:
    # Check that the reshuffled energies are similar to the original energy
    original_energy = np.sum(input_x ** 2)
    print(f"  Original signal energy: {original_energy:.5f}")
    print(f"  Reshuffled signal energies: {np.array(reshuffled_energy).mean():.5f}")
    print(f"  Difference between original and reshuffled energies: {np.abs(original_energy - np.array(reshuffled_energy).mean()):.6g}")

    return
