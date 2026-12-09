'''
The per-leg block tensor: one dense block per assignment of a sector to every leg, and the
contractions and decompositions over it.
'''
from typing import Sequence

from tentorch._ext import _engine
from tentorch.symmetry import Leg, Sector

Tensor = _engine.FlatTensor
'''One block tensor: the legs with their side, the charge, and a dense array per sector assignment.'''


def permute(tensor: Tensor, order: Sequence[int]) -> Tensor:
    '''Move the legs into the given order.'''
    return _engine.flat_permute(tensor, list(order))


def layout(tensor: Tensor, above: Sequence[int], below: Sequence[int]) -> Tensor:
    '''Read the legs with the given ones on the codomain and the rest on the domain.'''
    return _engine.flat_layout(tensor, list(above), list(below))


def conj(tensor: Tensor) -> Tensor:
    '''The entrywise conjugate, with the sides flipped and the charge dualised.'''
    return _engine.flat_conj(tensor)


def norm(tensor: Tensor) -> float:
    '''The squared Frobenius norm of the blocks.'''
    return _engine.flat_norm(tensor)


def inner(left: Tensor, right: Tensor) -> complex:
    '''The scalar product `sum conj(left) * right` over the blocks both hold.'''
    return _engine.flat_inner(left, right)


def contract(left: Tensor, right: Tensor, left_legs: Sequence[int],
             right_legs: Sequence[int]) -> Tensor:
    '''Sum one leg of `left` against one leg of `right` for every pair given.'''
    return _engine.flat_contract(left, right, list(left_legs), list(right_legs))


def einsum(spec: str, *operands: Tensor) -> Tensor:
    '''Contract the operands along the labels of the equation the way numpy writes it.'''
    return _engine.flat_einsum(spec, list(operands))


def entered(cat, legs: Sequence[Leg], above: Sequence[bool], qtotal: Sector, entry) -> Tensor:
    '''A tensor whose blocks a callback builds block by block from the sectors of its legs.'''
    return _engine.flat_entered(cat, list(legs), list(above), qtotal, entry)


def random(cat, legs: Sequence[Leg], above: Sequence[bool], qtotal: Sector, seed: int = 0) -> Tensor:
    '''A tensor whose blocks are random complex numbers.'''
    return _engine.flat_random(cat, list(legs), list(above), qtotal, seed)


__all__ = [
    'Tensor', 'conj', 'contract', 'einsum', 'entered', 'inner', 'layout', 'norm', 'permute',
    'random'
]
