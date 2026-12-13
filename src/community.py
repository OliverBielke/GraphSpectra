import pandas as pd
import numpy as np
from pathlib import Path
from scipy.sparse.linalg import eigsh
from scipy.sparse import csr_matrix

if __name__ == "__main__":
    ROOT = Path.cwd()
    graph: np.ndarray = pd.read_csv(Path(ROOT / "data" / "example1.dat"), sep=",").to_numpy()
    rows, cols = graph[:, 0], graph[:, 1]
    weights = np.ones(len(rows))
    sparse_graph = csr_matrix()
    eig_vals, eig_vectors = eigsh(graph)
    print(eig_vals)
    
    
