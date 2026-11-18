'''The planar leg move: a leg bent through its duality and two legs recoupled, with no braid.

`transpose` is the move a planar diagram allows, and it is what turns an operator into a matrix
product operator: an in leg has to be brought next to its out leg, and on a braided category
`permute` would multiply by $R$ on the way, which the diagram does not have.
'''
import pytest
import torch

from tentorch import Leg, contract, einsum, is_close, ising, norm, su2, svd, u1
from tentorch._ext import Tensor


def _leg(cat, sector):
    '''A leg with one multiplet of the given sector.'''
    return Leg(cat, [sector], (1,))


@pytest.mark.parametrize('cat, sector, charge', [(u1, (0,), (0,)), (ising, (1,), (0,)),
                                                 (su2, (2,), (0,))])
def test_a_tensor_read_another_way_and_back_is_itself(cat, sector, charge):
    '''Relocating the legs must be invertible, on every category.'''
    torch.manual_seed(3)
    a = _leg(cat, sector)
    tensor = Tensor.random(cat, [a, a], [a, a], charge)
    there = tensor.transpose([0, 2], [1, 3])
    back = there.transpose([0, 2], [1, 3])
    assert is_close(back, tensor, 1e-12, 1e-12)
    assert norm(there) == pytest.approx(norm(tensor), rel = 1e-12)


def test_a_transpose_does_not_braid_where_a_permute_does():
    '''On a braided but not symmetric category the two moves must differ, and only transpose is
    the identity when undone.'''
    torch.manual_seed(3)
    a = _leg(ising, (1,))
    tensor = Tensor.random(ising, [a, a], [a, a], (0,))
    once = tensor.permute([0, 2], [1, 3])
    assert not is_close(once.permute([0, 2], [1, 3]), tensor, 1e-12, 1e-12)
    assert is_close(tensor.transpose([0, 2], [1, 3]).transpose([0, 2], [1, 3]), tensor, 1e-12, 1e-12)


def test_a_bend_agrees_with_a_cut_turn_where_both_apply():
    '''A reading the cut can already turn to is a bend of one leg, and the two must agree.'''
    for cat, sector in ((u1, (0,)), (ising, (1,))):
        torch.manual_seed(4)
        a = _leg(cat, sector)
        tensor = Tensor.random(cat, [a, a], [], sector)
        turned = tensor.recut([0], [1])
        bent = tensor.transpose([0], [1])
        assert is_close(turned, bent, 1e-12, 1e-12)


@pytest.mark.parametrize('cat, sector', [(u1, (0,)), (ising, (1,))])
def test_the_fold_of_a_window_loses_nothing(cat, sector):
    '''Folding the in legs next to the out legs must keep the tensor, which is what an operator to
    matrix product operator construction needs: on a braided category a braid of the two legs would
    multiply each channel by its own $R$, which the tensor does not have.'''
    torch.manual_seed(5)
    a = _leg(cat, sector)
    window = Tensor.random(cat, [a, a], [a, a], (0,))
    folded = window.transpose([0, 2], [1, 3])
    first, values, second = svd(folded, [0, 1], absorb = 2)
    site = first.transpose([0], [2, 1])
    glued = einsum('Abc,Bde->Acde', site, second).transpose([0, 3], [1, 2])
    assert is_close(glued, window, 1e-11, 1e-11)
