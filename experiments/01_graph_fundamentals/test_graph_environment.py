
import numpy as np
import torch
from scipy.sparse import csr_matrix
from pygsp import graphs

# 1. Create a simple three-node graph
adjacency = np.array([
    [0, 1, 1],
    [1, 0, 0],
    [1, 0, 0]
])

G = graphs.Graph(csr_matrix(adjacency))
G.compute_laplacian()
G.compute_fourier_basis()

# 2. Define a graph signal (e.g., traffic speed)
signal = np.array([2.0, 3.0, 5.0])

# 3. Compute its Graph Fourier Transform
gft = G.U.T @ signal

# 4. Convert the signal into a PyTorch tensor
x = torch.tensor(signal, dtype=torch.float32)

print("Adjacency matrix:")
print(G.A.toarray())

print("\nGraph Laplacian:")
print(G.L.toarray())

print("\nGraph Fourier Transform:")
print(gft)

print("\nPyTorch tensor:")
print(x)

print("\nIntegration test completed successfully!")
