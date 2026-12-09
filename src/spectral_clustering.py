import numpy as np

def spectral_clustering(edges:np.ndarray):

	# Get the affinity matrix
	A = np.zeros((edges.max(), edges.max()))
	A[edges[:, 0]-1, edges[:, 1]-1] = 1

	D = np.diag(A.sum(axis=1)) # Sum the rows

	D_nsqrt = np.diag(np.diag(D)**(-0.5))
	L = D_nsqrt @ A @ D_nsqrt

	return


def communities(edges:np.ndarray):

	# Get the affinity matrix
	A = np.zeros((edges.max(), edges.max()))
	A[edges[:, 0]-1, edges[:, 1]-1] = 1

	D = np.diag(A.sum(axis=1)) # Sum the rows

	D_nsqrt = np.diag(np.diag(D)**(-0.5))
	L = D_nsqrt @ A @ D_nsqrt

	eigvals, _ = np.linalg.eig(L)
	sorted_eigvals = sorted(eigvals)

	biggest_diff = 0
	biggest_diff_idx = 0
	for i in range(1, len(sorted_eigvals)):
		diff = sorted_eigvals[i] - sorted_eigvals[i-1]
		if diff > biggest_diff:
			biggest_diff = diff
			biggest_diff_idx = i

	return len(sorted_eigvals) - biggest_diff_idx