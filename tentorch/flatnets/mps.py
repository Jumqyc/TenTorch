'''The matrix product state of the per-leg engine, in the mixed canonical form of its centre.'''
from typing import Iterable, Optional, TYPE_CHECKING

import torch

from tentorch._ext import Group, Leg, _engine, reachable_charges

if TYPE_CHECKING:
    from tentorch._ext import FlatTensor as Tensor


def identity(cat: Group, bond: Leg, middle: Leg, left: bool = True) -> Tensor:
    '''
    The tensor that closes an end of the chain: the identity on the bond it meets.
    Args:
      cat: the group of the legs.
      bond: the bond of the state.
      middle: the virtual leg of the operator.
      left: True for the left end, whose virtual leg meets the next operator site from below;
        False for the right end, whose virtual leg meets it from above.
    Returns:
      The tensor over the legs `(bond, middle, bond)`, with the sides `(above, above, below)` at the
      left end and `(below, above, above)` at the right one.
    '''
    above = [True, False, False] if left else [False, True, True]
    def entry(sectors):
        shape = (bond.multiplicity(_block_of(bond, tuple(sectors[0]))),
                 middle.multiplicity(_block_of(middle, tuple(sectors[1]))),
                 bond.multiplicity(_block_of(bond, tuple(sectors[2]))))
        data = torch.zeros(shape, dtype = torch.complex128)
        if tuple(sectors[0]) == tuple(sectors[2]) and tuple(sectors[1]) == cat.trivial():
            for copy in range(shape[0]):
                data[copy, 0, copy] = 1.0
        return data
    return _engine.flat_entered(cat, [bond, middle, bond], above, cat.trivial(), entry)


def _block_of(leg: Leg, sector: tuple[int, ...]) -> int:
    '''The block a leg carries one sector in.'''
    for block in range(leg.nblocks()):
        if tuple(leg.sector(block)) == sector:
            return block
    raise KeyError(sector)


class MPS:
    '''
    A matrix product state over a chain of sites, in the mixed canonical form of `center`.

    Args:
      tensors: one tensor per site, over the legs `(bond, physical, bond)`.
      physical: the physical leg of one site.
      center: the site that carries the orthogonality centre.
    '''

    def __init__(self, tensors: Iterable[Tensor], physical: Leg, center: int = 0) -> None:
        self.tensors = list(tensors)
        if not self.tensors:
            raise ValueError('A state needs at least one site.')
        self.physical = physical
        if not 0 <= center < len(self.tensors):
            raise IndexError(f'the centre {center} is outside the chain of {len(self.tensors)} sites')
        self.center = center
        self.canonicalize()

    @property
    def L(self) -> int:
        '''The number of sites.'''
        return len(self.tensors)

    @property
    def cat(self) -> Group:
        '''The group of the state.'''
        return self.tensors[0].cat

    @classmethod
    def random(cls, cat: Group, physical: Leg, length: int, sector = None, multiplets: int = 2,
               seed: int = 0) -> 'MPS':
        '''
        A random state with every bond of `multiplets` copies of each reachable sector.
        Args:
          cat: the group of the legs.
          physical: the physical leg of one site.
          length: the number of sites.
          sector: the total charge; the trivial one when omitted.
          multiplets: the copies of every bond sector.
          seed: the seed of the generator.
        Returns:
          The state, normalised.
        '''
        charge = cat.trivial() if sector is None else sector
        left = [reachable_charges(cat, [physical] * at) for at in range(length + 1)]
        tail = [reachable_charges(cat, [physical] * (length - at)) for at in range(length + 1)]
        bonds = []
        for at in range(length + 1):
            sectors = [bond for bond in left[at]
                       if any(cat.can_fuse_to(bond, reached, charge) for reached in tail[at])]
            bonds.append(Leg(cat, sectors, [multiplets] * len(sectors)))
        bonds[0] = bonds[-1] = Leg(cat, [charge], (1,))
        if not bonds[0].nblocks() or not bonds[-1].nblocks():
            raise ValueError(f'the charge {charge} admits no state of {length} sites')
        tensors = [_engine.flat_random(cat, [bonds[at], physical, bonds[at + 1]],
                                       [True, True, False], charge, seed + at)
                   for at in range(length)]
        return cls(tensors, physical)

    def _left_canonicalize(self, at: int) -> None:
        '''Make the site left isometric and carry the rest into its right neighbour.'''
        if not 0 <= at < self.L - 1:
            raise IndexError(f'index {at} has no site to its right in a chain of {self.L} sites')
        factor, rest = _engine.flat_qr(self.tensors[at], [0, 1])
        # a site reads (bond, physical, bond), so the new bond goes below on the left factor
        self.tensors[at] = _engine.flat_layout(factor, [0, 1], [2])
        joined = _engine.flat_contract(rest, self.tensors[at + 1], [1], [0])
        self.tensors[at + 1] = _engine.flat_layout(joined, [0, 1], [2])
        self.center = at + 1

    def _right_canonicalize(self, at: int) -> None:
        '''Make the site right isometric and carry the rest into its left neighbour.'''
        if not 0 < at < self.L:
            raise IndexError(f'index {at} has no site to its left in a chain of {self.L} sites')
        factor, rest = _engine.flat_rq(self.tensors[at], [0])
        self.tensors[at] = _engine.flat_layout(rest, [0, 1], [2])
        joined = _engine.flat_contract(self.tensors[at - 1], factor, [2], [0])
        self.tensors[at - 1] = _engine.flat_layout(joined, [0, 1], [2])
        self.center = at - 1

    def move_center(self, at: int) -> None:
        '''Move the orthogonality centre to a site, keeping the mixed canonical form.'''
        if not 0 <= at < self.L:
            raise IndexError(f'the centre {at} is outside the chain of {self.L} sites')
        while self.center < at:
            self._left_canonicalize(self.center)
        while self.center > at:
            self._right_canonicalize(self.center)

    def canonicalize(self) -> None:
        '''Bring the state to the mixed canonical form of the current centre.'''
        for at in range(self.center):
            self._left_canonicalize(at)
        for at in range(self.L - 1, self.center, -1):
            self._right_canonicalize(at)

    def norm(self) -> float:
        '''The norm of the state, the norm of the centre tensor.'''
        return _engine.flat_norm(self.tensors[self.center]) ** 0.5

    def normalize(self) -> None:
        '''Scale the state to unit norm.'''
        self.tensors[self.center] *= 1.0 / self.norm()

    def expectation(self, operator) -> complex:
        '''
        The expectation value of an operator in the state.
        Args:
          operator: the matrix product operator over the same physical leg.
        Returns:
          The value, complex in general.
        '''
        left = identity(self.cat, self.tensors[0].legs[0], operator.tensors[0].legs[0])
        for at, tensor in enumerate(self.tensors):
            left = _engine.flat_einsum('AIe,ePk,aqB,IqPJ->Bjk',
                                       [left, tensor, _engine.flat_conj(tensor),
                                        operator.tensors[at]])
        right = identity(self.cat, self.tensors[-1].legs[2], operator.tensors[-1].legs[3])
        return _engine.flat_inner(right, left)

    def __len__(self) -> int:
        return self.L

    def __repr__(self) -> str:
        return f'MPS(L={self.L}, bond={[tensor.legs[2].multiplets for tensor in self.tensors[:-1]]}, center={self.center})'


__all__ = ['MPS', 'identity']
