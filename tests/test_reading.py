'''Reading a tensor from another leg of its boundary: the cut of a reading turns for free, the leg the
reading starts from moves with $F$ alone, and only a leg that passes another leg is braided.'''
import pytest
import torch

from tentorch import Leg, einsum, fibonacci, is_close, ising, norm
from tentorch._ext import Tensor


def _site():
    '''
    A three-leg tensor over the Fibonacci category, read as (bond, charge | bond).
    Returns:
      The tensor; its blocks are one dense matrix over a handful of roots.
    '''
    torch.manual_seed(0)
    bond = Leg(fibonacci, [(0,), (1,)], (1, 1))
    return Tensor.random(fibonacci, [bond, Leg(fibonacci, [(1,)], [1])], [bond], (0,))


def _blocks(tensor):
    '''The blocks of a tensor keyed by their root pair.'''
    return tensor.to_tuple()[3]


def test_the_opening_moves_and_the_cut_stays():
    '''Turning the opening by one reads the tensor from its second leg on the side the cut leaves.'''
    tensor = _site()
    moved = tensor.rotate(1)
    assert [len(moved.codomain), len(moved.domain)] == [1, 2]
    assert moved.codomain[0] == tensor.codomain[1]
    assert moved.domain[0] == tensor.domain[0]
    assert moved.domain[1] == tensor.codomain[0]


def test_turning_the_opening_back_reads_the_same_tensor():
    '''A move of the opening and its reverse are the same tensor, entry for entry.'''
    tensor = _site()
    assert is_close(tensor.rotate(1).rotate(-1), tensor)


def test_a_whole_turn_of_the_opening_is_the_same_tensor():
    '''Moves that add up to a whole turn return the tensor they started from.'''
    tensor = _site()
    assert is_close(tensor.rotate(2).rotate(1), tensor)


def test_moving_the_opening_braids_nothing():
    '''The reading that moves the opening keeps the fusion trees of the braided one and drops the
    braid of every row: the two differ by a phase of modulus one, row by row, and by no scaling.'''
    tensor = _site()
    moved, braided = _blocks(tensor.rotate(1)), _blocks(tensor.permute([1], [0, 2]))
    seen = set()
    for key in moved:
        if key not in braided or moved[key].numel() != braided[key].numel():
            continue
        ratio = (moved[key].to(torch.complex128) / braided[key].to(torch.complex128)).reshape(-1)
        assert torch.allclose(ratio.abs(), torch.ones_like(ratio.abs()), atol = 1e-10)
        seen.update(round(float(value), 10) for value in torch.angle(ratio))
    assert len(seen) > 1


def test_a_placement_that_would_braid_is_refused():
    '''A contraction places its legs without turning one past another; the other order is an error and
    not a silent braid.'''
    bond = Leg(fibonacci, [(0,), (1,)], (1, 1))
    tensor = Tensor.random(fibonacci, [bond, Leg(fibonacci, [(1,)], [1])], [bond], (0,))
    with pytest.raises(ValueError, match = 'braid'):
        einsum('ApB->BAp', tensor)


@pytest.mark.parametrize('category, sectors', [
    (fibonacci, [(0,), (1,)]),
    (ising, [(0,), (1,), (2,)]),
])
def test_a_rotation_keeps_the_norm(category, sectors):
    '''A reading is a basis, so the norm of the tensor is the same in every one of them.'''
    bond = Leg(category, sectors, [1] * len(sectors))
    tensor = Tensor.random(category, [bond, Leg(category, [(1,)], [1])], [bond], (0,))
    assert norm(tensor.rotate(1)) == pytest.approx(norm(tensor), rel = 1e-12)


def test_rotations_add_up():
    '''Two moves of the opening read the tensor as one move by their sum, word for word.'''
    bond = Leg(fibonacci, [(0,), (1,)], (1, 1))
    tensor = Tensor.random(fibonacci, [bond, bond], [bond, bond], (0,))
    assert is_close(tensor.rotate(1).rotate(1), tensor.rotate(2))
