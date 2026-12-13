import numpy as np
from numpy.typing import NDArray

def spectral_clustering(edges:NDArray[np.int_], k:int):

	# Get the affinity matrix
	A = np.zeros((edges.max(), edges.max())) # (n, n)
	A[edges[:, 0]-1, edges[:, 1]-1] = 1 # (n, n)

	# Sum the rows
	D = np.diag(A.sum(axis=1)) # (n, n)

	# Get the L matrix
	D_nsqrt = np.diag(np.diag(D)**(-0.5)) # (n, n)
	L = D_nsqrt @ A @ D_nsqrt # (n, n)

	# Get the eigenvalues of L
	eigvals, _ = np.linalg.eig(L)
	sorted_eigvals = sorted(eigvals)



	return


def communities(edges:NDArray[np.int_]) -> int:
	"""Returns how many communities there are in the graph. 
	
	Args:
		edges (NDArray[int]): The numpy array of all the edges. 
	
	Returns:
		communities (int): The number of communities in the graph. """

	# Get the affinity matrix
	A = np.zeros((edges.max(), edges.max())) # (n, n)
	A[edges[:, 0]-1, edges[:, 1]-1] = 1 # (n, n)

	# Sum the rows
	D = np.diag(A.sum(axis=1)) # (n, n)

	# Get the L matrix
	D_nsqrt = np.diag(np.diag(D)**(-0.5)) # (n, n)
	L = D_nsqrt @ A @ D_nsqrt # (n, n)

	# Get the eigenvalues of L
	eigvals, _ = np.linalg.eig(L)
	sorted_eigvals = sorted(eigvals)

	# Find where the biggest jump in sorted eigenvalues is
	biggest_diff = 0
	biggest_diff_idx = 0
	for i in range(1, len(sorted_eigvals)):
		diff = sorted_eigvals[i] - sorted_eigvals[i-1]
		if diff > biggest_diff:
			biggest_diff = diff
			biggest_diff_idx = i

	return len(sorted_eigvals) - biggest_diff_idx