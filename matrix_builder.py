"""
Matrix save/load utilities for MMLU pipeline.
Matrix building is done directly in run_pipeline.py.
"""

import numpy as np


def save_matrix(matrix: np.ndarray, path: str = "results/matrix.npy"):
    np.save(path, matrix)
    print(f"Matrix saved to {path}")


def load_matrix(path: str = "results/matrix.npy") -> np.ndarray:
    matrix = np.load(path)
    print(f"Matrix loaded from {path}. Shape: {matrix.shape}")
    return matrix
