'''The Lanczos iteration for the per-leg engine: the lowest eigenpair of a Hermitian action.'''
from typing import Callable

import torch

from tentorch._ext import _engine


def lanczos(action: Callable, start, n_iter: int = 5, tol: float = 1e-12):
    '''
    The lowest eigenpair of a Hermitian action on the per-leg tensors, by the Lanczos iteration with
    full reorthogonalisation.
    Args:
      action: the map $v \\mapsto H v$, linear and Hermitian on the legs of `start`.
      start: the starting vector, in any normalisation.
      n_iter: the number of Krylov steps.
      tol: the norm below which a Krylov step ends the iteration.
    Returns:
      The lowest eigenvalue of the Krylov space, and the Ritz vector, normalised.
    '''
    if n_iter < 1:
        raise ValueError(f'Lanczos needs at least one step, not {n_iter}.')
    scale = _engine.flat_norm(start) ** 0.5
    if scale == 0.0:
        raise ValueError('Lanczos needs a starting vector of non-zero norm.')
    basis = [start * (1.0 / scale)]
    alphas: list[float] = []
    betas: list[float] = []
    for step in range(n_iter):
        image = action(basis[-1])
        alphas.append(_engine.flat_inner(basis[-1], image).real)
        image -= basis[-1] * alphas[-1]
        if step > 0:
            image -= basis[-2] * betas[-1]
        for _ in range(2):
            for vector in basis:
                image -= vector * _engine.flat_inner(vector, image)
        beta = _engine.flat_norm(image) ** 0.5
        if beta < tol:
            break
        betas.append(beta)
        basis.append(image * (1.0 / beta))
    size = len(alphas)
    matrix = torch.zeros((size, size), dtype = torch.float64)
    for step in range(size):
        matrix[step, step] = alphas[step]
    for step, beta in enumerate(betas[:size - 1]):
        matrix[step, step + 1] = beta
        matrix[step + 1, step] = beta
    values, vectors = torch.linalg.eigh(matrix)
    coefficients = vectors[:, 0]
    vector = basis[0] * float(coefficients[0])
    for step in range(1, size):
        vector += basis[step] * float(coefficients[step])
    return float(values[0]), vector * (1.0 / (_engine.flat_norm(vector) ** 0.5))
