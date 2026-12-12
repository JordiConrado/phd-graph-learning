# graph_functions.py

from pygsp import graphs
from tabulate import tabulate

# ----------------------------------------------------------
# Load Graph
# ----------------------------------------------------------
def load_graph(config, report):
    # graph_class will contain the name of the graph from the configuration file, e.g., "Minnesota"
    graph_class = getattr(graphs, config["graph"]["name"])
    # Create an intermediate graph where weights are boolean, and convert to float
    G_orig = graph_class(connected=True)
    W_float = G_orig.W.astype(float)

    # Create graph with float weights
    G = graphs.Graph(W_float, coords=G_orig.coords)

    # normalize the Laplacian matrix and computer the Fourier basis
    laplacian_type = 'normalized'  if config["graph"]["normalized"] else 'combinatorial'
    G.compute_laplacian(lap_type=laplacian_type)
    G.compute_fourier_basis()

    # Print atoms
    print("\n-- Atoms Data:")
    headers = ["Node", "Region", "Degree", "Role"]
    rows = []
    atom_centers_config = config["atom_centers"]
    for atom in atom_centers_config:
        rows.append([atom['node'], atom['region'], atom['degree'], atom['role']])

    print(tabulate(rows, headers=headers, tablefmt="github"))

    return G
