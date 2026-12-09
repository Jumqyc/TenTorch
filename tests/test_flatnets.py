'''The operator construction of the per-leg engine: the Heisenberg bond operator and its MPO.

The window is compared with the tree engine's, and the automaton that chains the windows is checked
against the bond sum itself.
'''
import torch

from tentorch import Leg, u1
from tentorch._ext import _engine

from tentorch import Leg, u1
from tentorch._ext import _engine
from tentorch.flatnets.heisenberg import default_physical, heisenberg, window
from tentorch.models.heisenberg import _window


def _blocks(tensor):
    '''The per-leg blocks of a per-leg tensor, keyed by the sectors of its legs.'''
    return _engine.flat_sector_blocks(tensor)


def _same(left, right, kept):
    '''Compare two per-leg tensors block by block, on the sectors of the first `kept` legs.'''
    expected = _blocks(left)
    got = _blocks(right)
    for key, data in got.items():
        head = key[:kept]
        if head not in expected:
            return False
        if not torch.allclose(expected[head].reshape(-1), data.reshape(-1), atol = 1e-12, rtol = 1e-12):
            return False
    return len(expected) == len(got)


def _identity(cat, physical):
    '''The identity operator over the physical leg of one site.'''
    def entry(sectors):
        data = torch.zeros(1, 1, dtype = torch.complex128)
        data[0, 0] = 1.0 if sectors[0] == sectors[1] else 0.0
        return data
    return _engine.flat_entered(cat, [physical, physical], [True, False], (0,), entry)


def test_the_conjugate_is_materialised():
    '''The tensor read through `flat_conj` is the entrywise conjugate, not a lazy view.'''
    leg = Leg(u1, [(0,), (1,), (-1,)], (2, 2, 2))
    tensor = _engine.flat_random(u1, [leg, leg], [True, False], (0,), 7)
    conjugate = _engine.flat_conj(tensor)
    # inner is `sum conj(left) * right`, so the value must be `sum conj(block)^2`, which a lazy view
    # would silently read as `sum conj(block) * block` instead.
    expected = sum((block.conj() ** 2).sum() for block in _engine.flat_sector_blocks(tensor).values())
    assert abs(_engine.flat_inner(tensor, conjugate) - expected) < 1e-12


def test_the_window_is_the_tree_engines_bond_operator():
    '''The bond operator over two sites has the entries of the tree engine's window.'''
    physical = default_physical(u1)
    expected = _blocks(_engine.flat_flatten(_window(u1, physical)))
    got = _blocks(window(u1, physical))
    assert set(expected) == set(got)
    for key in expected:
        assert torch.allclose(expected[key], got[key], atol = 1e-12, rtol = 1e-12)


def test_two_sites_are_the_window():
    '''Closing the automaton over two sites gives the bond operator.'''
    physical = default_physical(u1)
    sites = heisenberg(u1, 2).tensors
    joined = _engine.flat_contract(sites[0], sites[1], [3], [0])
    joined = _engine.flat_permute(joined, [1, 3, 2, 4, 0, 5])
    expected = window(u1, physical)
    assert _same(expected, joined, 4)


def test_three_sites_are_the_bond_sum():
    '''The automaton over three sites is the operator of the two bonds, not the identity as well.'''
    physical = default_physical(u1)
    bond = window(u1, physical)
    one = _identity(u1, physical)
    first = _engine.flat_einsum('abcd,ef->ABcdEf', [bond, one])
    second = _engine.flat_einsum('ab,cdef->AbCDef', [one, bond])
    second = _engine.flat_permute(second, [0, 2, 1, 4, 3, 5])
    expected = _engine.flat_add(first, second)
    sites = heisenberg(u1, 3).tensors
    joined = _engine.flat_contract(sites[0], sites[1], [3], [0])
    joined = _engine.flat_contract(joined, sites[2], [5], [0])
    joined = _engine.flat_permute(joined, [1, 3, 2, 4, 5, 6, 0, 7])
    assert _same(expected, joined, 6)
