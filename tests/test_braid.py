'''The braid of two legs: a block turns by the R matrix, the braid and its inverse undo each other
where R squared is not one, and a turn that is not a change of cut is refused.'''
import pytest
import torch

from tentorch._ext import Leg, Tensor, contract, inner, u1
from tentorch._ext import fibonacci
from tentorch.linalg import svd
from tentorch.tensors.tree import entered

TAU = (1,)


def _state(codomain: int, domain: int) -> Tensor:
    '''
    A Fibonacci tensor whose every entry is one.
    Args:
      codomain: how many tau legs the codomain holds.
      domain: how many tau legs the domain holds.
    Returns:
      The tensor, with tau on every leg and total charge tau.
    '''
    cat = fibonacci
    above = [Leg(cat, [TAU], (1,)) for _ in range(codomain)]
    under = [Leg(cat, [TAU], (1,)) for _ in range(domain)]

    def entry(tree_out, copy_out, tree_in, copy_in):
        return 1.0

    return entered(cat, above, under, entry, TAU)


def _flat(tensor: Tensor) -> torch.Tensor:
    '''
    Every block of a tensor read out in one vector, the blocks in the order of their keys.
    Args:
      tensor: the tensor to read.
    Returns:
      The coefficients, flattened, on the device of the tensor.
    '''
    blocks = tensor.to_tuple()[3]
    return torch.cat([blocks[key].flatten() for key in sorted(blocks, key = repr)])


def _r_diagonal(tensor: Tensor) -> torch.Tensor:
    '''
    The diagonal of the R matrix of two tau legs, on the device of a tensor.
    Args:
      tensor: a tensor on the device the comparison runs on.
    Returns:
      The two phases, the trivial charge and the tau charge.
    '''
    return torch.diagonal(fibonacci.R_symbol(TAU, TAU).to_dense()).to(tensor.device)


def test_a_braid_turns_each_charge_by_its_r_phase():
    state = _state(3, 0)
    assert torch.allclose(_flat(state.braid(0, 1)), _r_diagonal(state), atol = 1e-14)


def test_the_inverse_braid_undoes_the_braid():
    state = _state(3, 0)
    assert torch.allclose(_flat(state.braid(0, 1).braid(0, -1)), _flat(state), atol = 1e-14)


def test_the_braid_twice_is_r_squared_and_not_the_identity():
    state = _state(3, 0)
    twice = _flat(state.braid(0, 1).braid(0, 1))
    assert torch.allclose(twice, _r_diagonal(state) ** 2, atol = 1e-14)
    assert not torch.allclose(twice, _flat(state), atol = 1e-14)


def test_the_yang_baxter_relation_holds():
    state = _state(3, 0)
    left = state.braid(0, 1).braid(1, 1).braid(0, 1)
    right = state.braid(1, 1).braid(0, 1).braid(1, 1)
    assert torch.allclose(_flat(left), _flat(right), atol = 1e-14)


def test_a_braid_of_a_group_charge_is_its_own_inverse():
    cat = u1
    above = [Leg(cat, [(1,)], (1,)), Leg(cat, [(-1,)], (1,))]
    under = [Leg(cat, [(0,)], (1,))]

    def entry(tree_out, copy_out, tree_in, copy_in):
        return 1.0

    state = entered(cat, above, under, entry, (0,))
    assert torch.allclose(_flat(state.braid(0, 1)), _flat(state), atol = 1e-14)


def test_a_cut_that_reorders_the_codomain_is_refused():
    state = _state(3, 0)
    with pytest.raises(ValueError, match = 'braid and not a change of cut'):
        state.recut([1, 0, 2])


def test_a_cut_that_keeps_the_order_leaves_the_tensor_alone():
    state = _state(2, 2)
    assert torch.allclose(_flat(state.recut([0, 1])), _flat(state), atol = 1e-14)


def test_a_braid_twice_is_the_double_braid_and_not_the_identity():
    state = _state(3, 0)
    twice = _flat(state.braid(0, 1).braid(0, 1))
    assert torch.allclose(twice, _r_diagonal(state) ** 2, atol = 1e-14)
    assert not torch.allclose(twice, _flat(state), atol = 1e-14)


def test_a_split_over_a_named_cut_rebuilds_the_state():
    '''A Fibonacci tensor split at a named cut and glued back over the bond keeps its norm.'''
    state = _state(4, 0)
    norm = abs(inner(state, state))
    for left in ([0], [0, 1], [0, 1, 2]):
        right = [leg for leg in range(4) if leg not in left]
        factor, values, rest = svd(state, left, right, absorb = 1)
        assert abs(float(torch.linalg.vector_norm(values)) ** 2 - norm) < 1e-12
        glued = contract(factor, rest, [len(left)], [0])
        assert abs(abs(inner(glued, glued)) - norm) < 1e-12
