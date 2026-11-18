'''Reading a tensor along a bond that carries a charge: a leg that crosses the cut meets the dual space,
which the trees of the side it lands on close on, so the entries travel with it.'''
import pytest

from tentorch import Leg, u1
from tentorch._ext import inner
from tentorch.tensors.tree import entered


def _site(bond: Leg):
    '''
    A site over the codomain (trivial, physical) and the domain (bond), with a single block.
    Args:
      bond: the domain bond, one sector with one multiplet.
    Returns:
      The tensor, whose entry is one where the codomain tree couples to the charge of the bond.
    '''
    def entry(tree_out, copy_out, tree_in, copy_in):
        return 1.0 if tree_out.coupled == bond.sector(0) else 0.0

    return entered(u1, [Leg(u1, [(0,)], (1,)), Leg(u1, [(2,), (0,), (-2,)], (1, 1, 1))], [bond],
                   entry)


@pytest.mark.parametrize('above', [[1], [0, 2], [1, 2]])
def test_a_trivial_bond_keeps_its_norm(above):
    '''Reading a tensor along a trivial domain bond leaves the norm where it was.'''
    tensor = _site(Leg(u1, [(0,)], (1,)))
    below = [at for at in range(3) if at not in above]
    moved = tensor.permute(above, below)
    assert inner(moved, moved) == pytest.approx(inner(tensor, tensor))


@pytest.mark.parametrize('above', [[1], [0, 2], [1, 2]])
def test_a_charged_bond_keeps_its_norm(above):
    '''Reading a tensor along a charged domain bond leaves the norm where it was.'''
    tensor = _site(Leg(u1, [(2,)], (1,)))
    below = [at for at in range(3) if at not in above]
    moved = tensor.permute(above, below)
    assert inner(moved, moved) == pytest.approx(inner(tensor, tensor))
