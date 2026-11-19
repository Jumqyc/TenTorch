'''The chain operator of a window, and the transfer it is measured with.

`Hamiltonian.build` makes a chain of the window; `chain_of_window` reads the chain off the window's
own split, so the bond carries every channel the window carries.  Both are checked by a window whose
answer is known in advance: the identity on the two site space, whose sum over the bonds is the
number of bonds.
'''
import pytest

from tentorch import Leg, MPS, ising, u1
from tentorch.networks import MPO, Hamiltonian
from tentorch.networks.chain import chain_of_window
from tentorch.tensors.tree import entered


def _identity_pair(cat, physical):
    '''The identity on the two site space, as a window operator of two sites.'''
    def entry(tree_out, copy_out, tree_in, copy_in):
        return 1.0 if tree_out.coupled == tree_in.coupled else 0.0
    return entered(cat, [physical, physical], [physical, physical], entry)


def _state(cat, physical, length):
    '''A random normalised state of the chain.'''
    state = MPS.random(cat, physical, length, seed = 1)
    state.normalize()
    return state


@pytest.mark.parametrize('length', [2, 4, 6])
def test_the_identity_operator_carries_the_norm_of_the_state_on_u1(length):
    '''The expectation of the identity is the norm, on a bond that carries one charge per sector.'''
    physical = Leg(u1, [(0,)], (1,))
    state = _state(u1, physical, length)
    assert state.expectation(Hamiltonian(u1, physical, length).build()) == pytest.approx(1.0, abs = 1e-10)


@pytest.mark.parametrize('length', [4, 6])
def test_the_identity_operator_carries_the_norm_of_the_state_on_ising(length):
    '''The same on a charge whose fusion has two outcomes; the transfer of the state against the
    operator does not yet carry a bond of several sectors past one site.'''
    pytest.xfail('the transfer of the state against the operator loses a bond of several sectors')
    physical = Leg(ising, [(1,)], (1,))
    state = _state(ising, physical, length)
    assert state.expectation(Hamiltonian(ising, physical, length).build()) == pytest.approx(1.0, abs = 1e-10)


@pytest.mark.parametrize('length', [2, 4])
def test_the_chain_of_the_identity_window_counts_its_bonds_on_u1(length):
    '''Every bond carries one, so the sum is one fewer than the length.'''
    physical = Leg(u1, [(0,)], (1,))
    operator = MPO(chain_of_window(u1, physical, _identity_pair(u1, physical), length), physical, u1)
    assert _state(u1, physical, length).expectation(operator) == pytest.approx(length - 1, abs = 1e-10)


def test_the_chain_of_the_identity_window_counts_its_bonds_on_ising():
    '''The same on Ising, at the shortest length the transfer already handles.'''
    physical = Leg(ising, [(1,)], (1,))
    operator = MPO(chain_of_window(ising, physical, _identity_pair(ising, physical), 2), physical, ising)
    assert _state(ising, physical, 2).expectation(operator) == pytest.approx(1.0, abs = 1e-10)


@pytest.mark.parametrize('length', [4, 6])
def test_the_chain_of_the_identity_window_counts_its_bonds_on_ising_above_two_sites(length):
    '''The same over more sites, waiting on the transfer.'''
    pytest.xfail('the transfer of the state against the operator loses a bond of several sectors')
    physical = Leg(ising, [(1,)], (1,))
    operator = MPO(chain_of_window(ising, physical, _identity_pair(ising, physical), length), physical, ising)
    assert _state(ising, physical, length).expectation(operator) == pytest.approx(length - 1, abs = 1e-10)
