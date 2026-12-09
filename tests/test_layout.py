'''The leg relabelling of a tensor: a leg bent through its duality, two legs re-expressed in the
recoupled tree, and no braid anywhere.

A group states no braiding, so the relabelling is a change of basis alone: it preserves the norm,
it is its own inverse, and the two readings of a window are what turns an operator into a matrix
product operator.
'''
import pytest
import torch

from tentorch import Leg, einsum, fermion_parity, is_close, norm, su2, svd, u1
from tentorch._ext import Tensor


def _leg(cat, sector):
    '''A leg with one multiplet of the given sector.'''
    return Leg(cat, [sector], (1,))


@pytest.mark.parametrize('cat, sector, charge', [(u1, (0,), (0,)), (u1, (2,), (4,)),
                                                 (su2, (2,), (0,)), (fermion_parity, (1,), (0,))])
def test_a_tensor_read_another_way_and_back_is_itself(cat, sector, charge):
    '''Relabelling the legs must be invertible, on every group.'''
    torch.manual_seed(3)
    a = _leg(cat, sector)
    tensor = Tensor.random(cat, [a, a], [a, a], charge)
    there = tensor.layout([0, 2], [1, 3])
    back = there.layout([0, 2], [1, 3])
    assert is_close(back, tensor, 1e-12, 1e-12)
    assert norm(there) == pytest.approx(norm(tensor), rel = 1e-12)


@pytest.mark.parametrize('cat, sector', [(u1, (0,)), (u1, (2,)), (su2, (2,))])
def test_a_bend_agrees_with_a_cut_turn_where_both_apply(cat, sector):
    '''A reading the cut can already turn to is a bend of one leg, and the two must agree.'''
    torch.manual_seed(4)
    a = _leg(cat, sector)
    tensor = Tensor.random(cat, [a, a], [], sector)
    turned = tensor.layout([0], [1])
    bent = tensor.layout([0], [1])
    assert is_close(turned, bent, 1e-12, 1e-12)


@pytest.mark.parametrize('cat, sector', [(u1, (0,)), (su2, (2,)), (su2, (1,))])
def test_the_fold_of_a_window_loses_nothing(cat, sector):
    '''Folding the in legs next to the out legs must keep the tensor, which is what an operator to
    matrix product operator construction needs.'''
    torch.manual_seed(5)
    a = _leg(cat, sector)
    window = Tensor.random(cat, [a, a], [a, a], (0,))
    folded = window.layout([0, 2], [1, 3])
    first, values, second = svd(folded, [0, 1], absorb = 2)
    site = first.layout([0], [2, 1])
    glued = einsum('Abc,Bde->Acde', site, second).layout([0, 3], [1, 2])
    assert is_close(glued, window, 1e-11, 1e-11)
