'''The Ising category: one sector of quantum dimension the square root of two, a fermion, and a
braiding that is not its own inverse.'''
import cmath
import math

import pytest
import torch

from tentorch import Leg, contract, is_close, ising, norm, svd
from tentorch._ext import Tensor

ONE, SIGMA, PSI = (0,), (1,), (2,)


def _leg(sector):
    '''A leg with one multiplet of the given sector.'''
    return Leg(ising, [sector], [1])


def test_the_quantum_dimensions_solve_the_fusion_rule():
    '''The dimension equation d_a d_b = sum_c N^c_{ab} d_c reads d_sigma^2 = 1 + 1 on sigma.'''
    assert ising.q_dim(ONE) == pytest.approx(1.0)
    assert ising.q_dim(PSI) == pytest.approx(1.0)
    assert ising.q_dim(SIGMA) == pytest.approx(math.sqrt(2.0))
    assert ising.q_dim(SIGMA) ** 2 == pytest.approx(ising.q_dim(ONE) + ising.q_dim(PSI))


def test_the_fusion_rules():
    '''Every outcome of a pair of sectors, in the order the fusion table fixes.'''
    def outcomes(a, b):
        return [(outcome.sector, outcome.multiplicity) for outcome in ising.outcomes(a, b)]

    assert outcomes(SIGMA, SIGMA) == [(ONE, 1), (PSI, 1)]
    assert outcomes(PSI, PSI) == [(ONE, 1)]
    assert outcomes(SIGMA, PSI) == [(SIGMA, 1)]
    assert outcomes(ONE, SIGMA) == [(SIGMA, 1)]


def test_the_only_nontrivial_recoupling_is_the_hadamard_matrix():
    '''F on four sigma is the Hadamard matrix, so it squares to the identity.'''
    hadamard = ising.F_symbol(SIGMA, SIGMA, SIGMA, SIGMA).detach().cpu()
    root = 1.0 / math.sqrt(2.0)
    expected = torch.tensor([[root, root], [root, -root]], dtype=hadamard.dtype)
    assert torch.allclose(hadamard, expected, atol=1e-12)
    identity = torch.eye(2, dtype=hadamard.dtype)
    assert torch.allclose(hadamard @ hadamard, identity, atol=1e-12)
    assert torch.allclose(hadamard @ hadamard.conj().T, identity, atol=1e-12)


def test_the_other_recouplings_are_the_identity():
    '''A recoupling that moves a trivial or a psi leg has one entry per coupling, all of them 1.'''
    for a, b, c, d in [(SIGMA, PSI, SIGMA, SIGMA), (PSI, SIGMA, SIGMA, SIGMA), (SIGMA, SIGMA, SIGMA, ONE)]:
        value = ising.F_symbol(a, b, c, d).detach().cpu()
        if value.numel():
            assert torch.allclose(value, torch.ones_like(value), atol=1e-12)


def test_the_braiding_is_a_phase_that_is_not_its_own_inverse():
    '''R(sigma, sigma) is diagonal with phases e^{-i pi / 8} and e^{3 i pi / 8}, so R^2 is not 1.'''
    braid = ising.R_symbol(SIGMA, SIGMA).detach().cpu()
    expected = torch.tensor([cmath.exp(-1j * math.pi / 8), cmath.exp(3j * math.pi / 8)],
                            dtype=braid.dtype)
    assert torch.allclose(braid.diagonal(), expected, atol=1e-12)
    assert torch.allclose(braid.diagonal().abs(), torch.ones(2, dtype=braid.real.dtype), atol=1e-12)
    identity = torch.eye(2, dtype=braid.dtype)
    assert (braid @ braid - identity).abs().max().item() > 0.1


def test_psi_is_a_fermion_and_the_two_orders_of_sigma_and_psi_are_inverse():
    '''R(psi, psi) = -1, and R(sigma, psi) R(psi, sigma) = 1 because the two orders undo each other.'''
    minus_one = torch.tensor([[-1.0 + 0j]], dtype=torch.complex128)
    assert torch.allclose(ising.R_symbol(PSI, PSI).detach().cpu(), minus_one)
    forward = ising.R_symbol(SIGMA, PSI).detach().cpu()
    backward = ising.R_symbol(PSI, SIGMA).detach().cpu()
    assert torch.allclose(forward @ backward, torch.ones_like(forward), atol=1e-12)


def test_the_norm_is_the_contraction_with_the_conjugate():
    '''Summing every leg of a tensor against its conjugate must give the square of its norm.'''
    torch.manual_seed(0)
    tensor = Tensor.random(ising, [_leg(SIGMA), _leg(SIGMA)], [], (0,))
    conjugate = tensor.conj()
    squared = contract(tensor, conjugate, [0, 1], [0, 1])
    assert norm(squared) == pytest.approx(norm(tensor) ** 2, rel=1e-10)


def test_a_split_keeps_the_norm():
    '''A Schmidt split with the values absorbed keeps the norm of the state it splits.'''
    torch.manual_seed(0)
    tensor = Tensor.random(ising, [_leg(SIGMA), _leg(SIGMA), _leg(SIGMA)], [], (0,))
    first, values, second = svd(tensor, [0], absorb=2)
    glued = contract(first, second, [first.nlegs() - 1], [0])
    assert is_close(glued, glued)
    assert norm(glued) == pytest.approx(norm(tensor), rel=1e-10)
