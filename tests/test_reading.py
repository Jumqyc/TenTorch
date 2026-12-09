'''Reading a tensor from another leg of its boundary.

A reading is a pure relabelling: the legs that trade places are re-expressed with the associator
alone.  A group has no braiding, so no phase enters, a reading and its inverse are the same tensor
word for word, and two readings in a row are the one reading their composition names.
'''
import pytest
import torch

from tentorch import Leg, einsum, is_close, norm, su2, u1, z_n
from tentorch._ext import Tensor


def _site(cat, bond_sectors, physical):
    '''
    A three-leg tensor over a group, read as (bond, physical | bond).
    Args:
      cat: the group of the legs.
      bond_sectors: the sectors of the bond, one multiplet each.
      physical: the sectors of the physical leg.
    Returns:
      The tensor, drawn from a fixed seed.
    '''
    torch.manual_seed(0)
    bond = Leg(cat, bond_sectors, [1] * len(bond_sectors))
    return Tensor.random(cat, [bond, Leg(cat, physical, [1] * len(physical))], [bond], (0,))


def test_a_reading_moves_the_opening_and_the_cut():
    '''Reading from the second leg on moves the first leg across the cut, conjugated.'''
    tensor = _site(u1, [(0,), (2,)], [(0,)])
    moved = tensor.layout([1], [0, 2])
    assert [len(moved.codomain), len(moved.domain)] == [1, 2]
    assert moved.codomain[0] == tensor.codomain[1]
    assert moved.domain[0] == tensor.codomain[0].conj()
    assert moved.domain[1] == tensor.domain[0]


def test_a_reading_and_its_inverse_are_the_same_tensor():
    '''The legs that crossed the cut cross back, so the tensor returns entry for entry.'''
    tensor = _site(u1, [(0,), (2,)], [(2,)])
    there = tensor.layout([1], [0, 2])
    assert is_close(there.layout([1, 0], [2]), tensor)


def test_two_readings_are_the_reading_their_composition_names():
    '''Reading through an intermediate layout is the tensor read in the composed one.'''
    tensor = _site(u1, [(0,), (2,)], [(0,)])
    through = tensor.layout([1], [0, 2]).layout([1, 0], [2])
    assert is_close(through, tensor.layout([0, 1], [2]))


def test_an_einsum_may_place_its_legs_in_any_order():
    '''The equation names the side and the order of the output; every placement is reachable.'''
    tensor = _site(u1, [(0,), (2,)], [(2,)])
    placed = einsum('ApB->BAp', tensor)
    assert [len(placed.codomain), len(placed.domain)] == [2, 1]
    assert is_close(placed, tensor.layout([2, 0], [1]))


@pytest.mark.parametrize('cat, bond_sectors, physical', [
    (u1, [(0,), (2,)], [(2,)]),
    (su2, [(0,), (2,)], [(2,)]),
    (z_n(3), [(0,), (1,)], [(1,)]),
])
def test_a_reading_keeps_the_norm(cat, bond_sectors, physical):
    '''A reading is a basis, so the norm of the tensor is the same in every one of them.'''
    tensor = _site(cat, bond_sectors, physical)
    assert norm(tensor.layout([1], [0, 2])) == pytest.approx(norm(tensor), rel = 1e-12)


def test_a_chained_reading_is_one_reading():
    '''Reading through two layouts is the tensor read in the final one, on a charged bond.'''
    tensor = _site(su2, [(0,), (2,), (4,)], [(2,)])
    twice = tensor.layout([1], [0, 2]).layout([1, 0], [2])
    assert is_close(twice, tensor.layout([0, 1], [2]), 1e-12, 1e-12)
