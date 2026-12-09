'''
The per-leg tensor network library: a group, a tensor that stores one dense block per assignment of
a sector to every leg, its decompositions, and the matrix product state, operator and driver on it.
'''
from tentorch.symmetry import (Group, Leg, Sector, fermion_parity, no_symmetry, su2, su3, u1, z_n)
from tentorch.tensors import (Tensor, conj, contract, einsum, entered, inner, layout, norm, permute,
                              random)
from tentorch._ext import _engine
from tentorch.flatnets.heisenberg import heisenberg
from tentorch.flatnets.mpo import MPO
from tentorch.flatnets.mps import MPS
from tentorch.flatnets.dmrg import DMRG, dmrg


def svd(tensor, left, max_bond = None, tol = 0.0, absorb = 0):
    '''The singular value decomposition along a split of the legs: two factors and the values.'''
    return _engine.flat_svd(tensor, list(left), max_bond, tol, absorb)


def svdvals(tensor, left):
    '''The singular values of a split, without truncation.'''
    return _engine.flat_svdvals(tensor, list(left))


def qr(tensor, left):
    '''The QR decomposition along a split: the orthonormal factor and the triangular one.'''
    return _engine.flat_qr(tensor, list(left))


def rq(tensor, left):
    '''The RQ decomposition along a split: the triangular factor and the orthonormal one.'''
    return _engine.flat_rq(tensor, list(left))


__all__ = [
    'DMRG', 'Group', 'Leg', 'MPO', 'MPS', 'Sector', 'Tensor', 'conj', 'contract', 'dmrg', 'einsum',
    'entered', 'fermion_parity', 'heisenberg', 'inner', 'layout', 'no_symmetry', 'norm', 'permute',
    'qr', 'random', 'rq', 'su2', 'su3', 'svd', 'svdvals', 'u1', 'z_n'
]
