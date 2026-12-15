import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans

def spectral_clustering(edges:NDArray[np.int_], k:int) -> NDArray[np.int_]:
	"""Perform spectral clustering. 
	
	Args:
		edges (NDArray[int]): The numpy array of all the edges. Shape (int, int). 
	
	Returns:
		cluster_labels (NDArray[int]): Cluster label for each point. Shape (n). """

	_, eigvects = eig_L(edges=edges)

	# Form the X matrix
	X = eigvects[:, :k] # (n, k)

	# Form the Y matrix by normalizing the rows
	norm = np.linalg.norm(X, axis=-1, keepdims=True) # (n, 1)
	Y = X / norm # (n, k)

	# Cluster the rows of Y
	cluster_labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Y) # (n,)

	return cluster_labels


def communities(edges:NDArray[np.int_]) -> int:
	"""Returns how many communities there are in the graph. 
	
	Args:
		edges (NDArray[int]): The numpy array of all the edges. Shape (int, int). 
	
	Returns:
		communities (int): The number of communities in the graph. """

	eigvals, eigvecs = eig_L(edges=edges)

	# Reverse order to ascending
	sorted_eigvals = eigvals
	sorted_eigvecs = eigvecs

	# Find where the biggest jump in sorted eigenvalues is
	biggest_diff = 0
	biggest_diff_idx = 0
	for i in range(1, len(sorted_eigvals)):
		diff = abs(sorted_eigvals[i] - sorted_eigvals[i-1])
		if diff > biggest_diff:
			biggest_diff = diff
			biggest_diff_idx = i

	return biggest_diff_idx, sorted_eigvals, sorted_eigvecs


def eig_L(edges:NDArray[np.int_]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
	"""Get the eigenvalues and vectors sorted in descending order from the matrix L. 
	
	Args:
		edges (NDArray[int]): The numpy array of all the edges. Shape (int, int). 
		
	Returns:
		eigenvalues (NDArray[float64]): The eigenvalues sorted in descending order. Shape (n)
		eigenvectors (NDArray[float64]): The eigenvectors sorted in the same order as the eigenvalues. Shape (n, n)"""

	# Get the affinity matrix
	A = np.zeros((edges.max(), edges.max())) # (n, n)
	A[edges[:, 0]-1, edges[:, 1]-1] = 1 # (n, n)

	# Sum the rows
	D = np.diag(A.sum(axis=1)) # (n, n)

	# Get the L matrix
	D_nsqrt = np.diag(np.diag(D)**(-0.5)) # (n, n)
	L = D_nsqrt @ A @ D_nsqrt # (n, n)

	# Get the eigenvalues of L in ascending order (can use eigh because L is real and symmetric)
	eigvals, eigvects = np.linalg.eigh(L)

	#Check that the eigenvectors are orthonormal
	orth_check = eigvects @ eigvects.T
	assert np.all(np.isclose(orth_check, np.eye(*orth_check.shape)))

	# Reverse to descending order
	eigvals_sort = eigvals[::-1]
	eigvects_sort = eigvects[:, ::-1]

	return eigvals_sort, eigvects_sort
