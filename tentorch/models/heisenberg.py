r'''
The spin-$\tfrac12$ Heisenberg chain, written as the window operator of one bond and handed to the
projector entrance of `Hamiltonian`.

$$H = \sum_i \vec S_i \cdot \vec S_{i+1}
    = \sum_i \left(S^z_i S^z_{i+1} + \tfrac12 S^+_i S^-_{i+1} + \tfrac12 S^-_i S^+_{i+1}\right)$$
'''

from typing import Optional

from tentorch._ext import FusionCategory, FusionTree, Leg, Tensor
from tentorch.networks.mpo import Hamiltonian, MPO
from tentorch.symmetry import NoSymmetry
from tentorch.tensors.tree import entered


def _spin(cat: FusionCategory, sector: object, copy: int) -> int:
    '''
    The spin a block of the physical leg stands for.
    Args:
      cat: the category of the leg, whose sectors are the charge $2 S^z$ or a single sector whose
        copies are the spin.
      sector: the sector of the physical leg.
      copy: the copy of that sector, which tells the spins apart when the sector does not.
    Returns:
      The spin, $+1$ up and $-1$ down.
    '''
    if isinstance(cat, NoSymmetry):
        return 1 - 2 * copy
    return 1 if sector[0] > 0 else -1


def _window(cat: FusionCategory, physical: Leg) -> Tensor:
    r'''
    The operator of one bond, $\vec S_1 \cdot \vec S_2$, over the physical legs of its two sites.
    Args:
      cat: the category of the legs.
      physical: the physical leg of one site.
    Returns:
      The tensor, over the codomain (out, out) and the domain (in, in) of the two sites.
    '''

    def entry(tree_out: FusionTree, copy_out: tuple[int, ...], tree_in: FusionTree,
              copy_in: tuple[int, ...]) -> complex:
        '''The matrix element of $\\vec S_1 \\cdot \\vec S_2$ at one pair of trees.'''
        out = [_spin(cat, tree_out.sectors[at], copy_out[at]) for at in (0, 1)]
        into = [_spin(cat, tree_in.sectors[at], copy_in[at]) for at in (0, 1)]
        along = _coordinate(out[0], into[0]) * _coordinate(out[1], into[1])
        across = (_raising(out[0], into[0]) * _lowering(out[1], into[1])
                  + _lowering(out[0], into[0]) * _raising(out[1], into[1]))
        return along + 0.5 * across

    return entered(cat, [physical, physical], [physical, physical], entry)


def _coordinate(out: int, into: int) -> float:
    '''The entry of $S^z$, which is diagonal.'''
    return 0.5 * out if out == into else 0.0


def _raising(out: int, into: int) -> float:
    '''The entry of $S^+$, which takes a spin down to a spin up.'''
    return 1.0 if out > into else 0.0


def _lowering(out: int, into: int) -> float:
    '''The entry of $S^-$, which takes a spin up to a spin down.'''
    return 1.0 if out < into else 0.0


def _default_physical(cat: FusionCategory) -> Leg:
    '''
    The physical leg of a spin half site.
    Args:
      cat: the category of the leg, whose sectors are the charge $2 S^z$ or a single sector whose
        copies are the spin.
    Returns:
      The leg, with the two spins either as two sectors or as two copies of one.
    '''
    if isinstance(cat, NoSymmetry):
        return Leg(cat, [(0,)], (2,))
    return Leg(cat, [(1,), (-1,)], (1, 1))


def heisenberg(cat: FusionCategory, length: int, coupling: float = 1.0,
               physical: Optional[Leg] = None) -> MPO:
    '''
    The nearest neighbour Heisenberg chain.
    Args:
      cat: the category of the legs.
      length: the number of sites.
      coupling: the coefficient in front of every bond term.
      physical: the physical leg of one site; the one of the category when omitted.
    Returns:
      The operator, whose virtual leg carries the rows of the bond operator's Schmidt decomposition.
    Raises:
      ValueError: when the length leaves no bond to couple.
    '''
    if length < 2:
        raise ValueError(f'a chain with two site terms needs two sites, not {length}')
    if physical is None:
        physical = _default_physical(cat)
    chain = Hamiltonian(cat, physical, length)
    chain.add_projector(_window(cat, physical), coupling)
    return chain.build()
