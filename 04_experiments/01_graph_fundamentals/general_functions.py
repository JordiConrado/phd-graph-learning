# general_functions.py
import numpy as np
import yaml

from matplotlib.collections import PathCollection

def smart_float_format(x, decimals=5, sci_decimals=2, threshold=1e-4):
    if x != 0 and abs(x) < threshold:
        return f"{x:.{sci_decimals}e}"
    return f"{x:.{decimals}f}"

def setup_numpy_formatting(decimals=5, sci_decimals=2, threshold=1e-4):
    np.set_printoptions(
        precision=decimals,
        suppress=True,
        formatter={
            'float_kind': lambda x: smart_float_format(x, decimals, sci_decimals, threshold)
        }
    )

class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()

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


    print(f"  | {'Degree':^6} | {'Nodes':^5} | {'Mean':^7} |")
    print(f"  |{'-' * 8}|{'-' * 7}|{'-' * 9}|")

    for degree in np.unique(degrees):
        values = signal[degrees == degree]
        print(
            f"  | {degree:>6.0f} | "
            f"{len(values):>5.0f} | "
            f"{values.mean():>7.5f} |"
        )

    print(f"\n  {description} shape: {signal.shape}")
    print(f"  {description} minimum value: {smart_float_format(np.min(signal))}")
    print(f"  {description} maximum value: {smart_float_format(np.max(signal))}")
    print(f"  {description} mean value: {smart_float_format(np.mean(signal))}")
    print(f"  {description} spatial energy: {smart_float_format(spatial_energy_f)}")

    if print_node_values:
        print(f"\n  First 20 elements of {description}:\n {signal[:20]}")

        # print x-signal values at nodes 96, 101, and 115
        print(f"\n  {description} value at node 96: {smart_float_format(signal[96])}")
        print(f"  {description} value at node 101: {smart_float_format(signal[101])}")
        print(f"  {description} value at node 115: {smart_float_format(signal[115])}")



# ============================================================
# LOAD CONFIGURATION
# ============================================================

def load_config(config_path):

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

        # Events parameters
        "events": {
            "type": cfg["events"]["type"],
            "repeat": cfg["events"]["repeat"],
            "value": float(cfg["events"]["value"]),
            "value_type": cfg["events"]["value_type"],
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


def log(message, silent=False):
    """Log a message to the console """
    if not silent:
        print(message)