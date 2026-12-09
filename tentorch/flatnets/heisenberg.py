r'''
The spin-$\tfrac12$ Heisenberg chain on the per-leg engine.

$$H = \sum_i \vec S_i \cdot \vec S_{i+1}
    = \sum_i \left(S^z_i S^z_{i+1} + \tfrac12 S^+_i S^-_{i+1} + \tfrac12 S^-_i S^+_{i+1}\right)$$

The operator is a matrix product operator over an automaton of four virtual states: the identity and
one channel for each of $S^z$, $S^+$ and $S^-$, which opens at the left site of a bond and closes at
the right one.  The virtual leg carries the charge of the channel, $2 S^z$ in the $U(1)$ case.
'''
from typing import Optional

import torch

from tentorch._ext import Group, Leg
from tentorch._ext import _engine
from tentorch.symmetry import NoSymmetry

# The automaton states: the vacuum at the left end, the three channels, and the vacuum at the right
# end, which a channel has to reach so that the all-identity path carries no Hamiltonian term.
LEFT, COORDINATE, RAISING, LOWERING, RIGHT = 0, 1, 2, 3, 4


def _spin(cat: Group, sector: tuple[int, ...], copy: int = 0) -> int:
    '''The spin one physical entry stands for, +1 up and -1 down.'''
    if isinstance(cat, NoSymmetry):
        return 1 - 2 * copy
    return 1 if sector[0] > 0 else -1


def _coordinate(out: int, into: int) -> float:
    '''The entry of $S^z$, which is diagonal.'''
    return 0.5 * out if out == into else 0.0


def _raising(out: int, into: int) -> float:
    '''The entry of $S^+$, which takes a down spin to an up one.'''
    return 1.0 if out > into else 0.0


def _lowering(out: int, into: int) -> float:
    '''The entry of $S^-$, which takes an up spin to a down one.'''
    return 1.0 if out < into else 0.0


def default_physical(cat: Group) -> Leg:
    '''
    The physical leg of a spin half site.
    Args:
      cat: the group of the leg.
    Returns:
      The leg: two sectors carrying $2 S^z$, or one sector with two copies.
    '''
    if isinstance(cat, NoSymmetry):
        return Leg(cat, [(0,)], (2,))
    return Leg(cat, [(1,), (-1,)], (1, 1))


def bond_leg(cat: Group) -> Leg:
    '''
    The virtual leg of the Heisenberg automaton: two vacua and the three channels.
    Args:
      cat: the group of the leg.
    Returns:
      The leg, whose sector is the charge its channel carries.
    '''
    if isinstance(cat, NoSymmetry):
        return Leg(cat, [(0,)], (5,))
    return Leg(cat, [(-2,), (0,), (2,)], (1, 3, 1))


def trivial_leg(cat: Group) -> Leg:
    '''A virtual leg with the identity state alone, which closes an end of the chain.'''
    return Leg(cat, [(0,)], (1,))


def _block_of(leg: Leg, sector: tuple[int, ...]) -> int:
    '''The block a leg carries one sector in.'''
    for block in range(leg.nblocks()):
        if tuple(leg.sector(block)) == sector:
            return block
    raise KeyError(sector)


def _states(cat: Group, leg: Leg, end: Optional[str] = None) -> dict[int, tuple[int, int]]:
    '''
    Where the automaton states sit on one virtual leg.
    Args:
      cat: the group of the leg.
      leg: the virtual leg.
      end: `left` or `right` when the leg closes an end of the chain.
    Returns:
      The (block, copy) pair of every state the leg carries, keyed by the state.
    '''
    if isinstance(cat, NoSymmetry):
        count = leg.multiplicity(0)
        if count == 5:
            return {state: (0, state) for state in range(5)}
        return {LEFT if end == 'left' else RIGHT: (0, 0)}
    states = {LEFT: (_block_of(leg, (0,)), 0)}
    if leg.multiplicity(states[LEFT][0]) > 1:
        states[COORDINATE] = (states[LEFT][0], 1)
        states[RIGHT] = (states[LEFT][0], 2)
        states[RAISING] = (_block_of(leg, (2,)), 0)
        states[LOWERING] = (_block_of(leg, (-2,)), 0)
    else:
        states.clear()
        states[LEFT if end == 'left' else RIGHT] = (0, 0)
    return states


def _channel(state: int, out: int, into: int) -> float:
    '''The entry of the operator the channel carries at one pair of spins.'''
    if state == COORDINATE:
        return _coordinate(out, into)
    if state == RAISING:
        return _raising(out, into)
    if state == LOWERING:
        return _lowering(out, into)
    return 0.0


def window(cat: Group, physical: Optional[Leg] = None, coupling: float = 1.0):
    r'''
    The operator of one bond, $\vec S_1 \cdot \vec S_2$, over the physical legs of two sites.
    Args:
      cat: the group of the legs.
      physical: the physical leg of one site; the one of the group when omitted.
      coupling: the coefficient in front of the bond term.
    Returns:
      The tensor over the legs `(out 1, out 2, in 1, in 2)`.
    '''
    if physical is None:
        physical = default_physical(cat)

    def entry(sectors):
        copies = [range(physical.multiplicity(_block_of(physical, tuple(one)))) for one in sectors]
        shape = tuple(len(one) for one in copies)
        data = torch.zeros(shape, dtype = torch.complex128)
        for out1 in copies[0]:
            for out2 in copies[1]:
                for in1 in copies[2]:
                    for in2 in copies[3]:
                        out = [_spin(cat, sectors[0], out1), _spin(cat, sectors[1], out2)]
                        into = [_spin(cat, sectors[2], in1), _spin(cat, sectors[3], in2)]
                        along = _coordinate(out[0], into[0]) * _coordinate(out[1], into[1])
                        across = (_raising(out[0], into[0]) * _lowering(out[1], into[1])
                                  + _lowering(out[0], into[0]) * _raising(out[1], into[1]))
                        data[out1, out2, in1, in2] = (along + 0.5 * across) * coupling
        return data

    return _engine.flat_entered(cat, [physical, physical, physical, physical],
                                [True, True, False, False], (0,), entry)


def site(cat: Group, physical: Optional[Leg] = None, left: Optional[Leg] = None,
         right: Optional[Leg] = None, coupling: float = 1.0):
    r'''
    One site of the Heisenberg operator, with the automaton on its virtual legs.
    Args:
      cat: the group of the legs.
      physical: the physical leg of one site; the one of the group when omitted.
      left: the left virtual leg; the left end of the chain when omitted.
      right: the right virtual leg; the right end of the chain when omitted.
      coupling: the coefficient in front of the bond term.
    Returns:
      The tensor over the legs `(left, out, in, right)`.
    '''
    if physical is None:
        physical = default_physical(cat)
    left_is_end = left is None
    right_is_end = right is None
    if left_is_end:
        left = trivial_leg(cat)
    if right_is_end:
        right = trivial_leg(cat)
    left_states = _states(cat, left, 'left' if left_is_end else None)
    right_states = _states(cat, right, 'right' if right_is_end else None)

    def entry(sectors):
        left_block = _block_of(left, tuple(sectors[0]))
        out_block = _block_of(physical, tuple(sectors[1]))
        in_block = _block_of(physical, tuple(sectors[2]))
        right_block = _block_of(right, tuple(sectors[3]))
        shape = (left.multiplicity(left_block), physical.multiplicity(out_block),
                 physical.multiplicity(in_block), right.multiplicity(right_block))
        data = torch.zeros(shape, dtype = torch.complex128)
        for out_copy in range(shape[1]):
            for in_copy in range(shape[2]):
                out = _spin(cat, sectors[1], out_copy)
                into = _spin(cat, sectors[2], in_copy)
                for left_state, (lb, lc) in left_states.items():
                    if lb != left_block:
                        continue
                    for right_state, (rb, rc) in right_states.items():
                        if rb != right_block:
                            continue
                        value = 0.0
                        if left_state == LEFT:
                            # The vacuum continues, or a channel opens with its operator.
                            if right_state == LEFT:
                                value = 1.0 if out == into else 0.0
                            elif right_state in (COORDINATE, RAISING, LOWERING):
                                value = _channel(right_state, out, into)
                        elif left_state == RIGHT and right_state == RIGHT:
                            # After a bond term has closed, the rest of the chain is the identity.
                            value = 1.0 if out == into else 0.0
                        elif right_state == RIGHT:
                            # A channel that was open at the left site closes here, with the weight
                            # of the bond term: 1 for S^z and 1/2 for the raising and lowering pairs.
                            if left_state == COORDINATE:
                                value = coupling * _coordinate(out, into)
                            elif left_state == RAISING:
                                value = coupling * 0.5 * _lowering(out, into)
                            elif left_state == LOWERING:
                                value = coupling * 0.5 * _raising(out, into)
                        data[lc, out_copy, in_copy, rc] = value
        return data

    return _engine.flat_entered(cat, [left, physical, physical, right],
                                [True, True, False, False], (0,), entry)


def heisenberg(cat: Group, length: int, coupling: float = 1.0,
               physical: Optional[Leg] = None):
    '''
    The nearest neighbour Heisenberg operator as one tensor per site.
    Args:
      cat: the group of the legs.
      length: the number of sites.
      coupling: the coefficient in front of every bond term.
      physical: the physical leg of one site; the one of the group when omitted.
    Returns:
      The site tensors, whose virtual legs meet along the chain.
    '''
    if length < 2:
        raise ValueError(f'a chain with two site terms needs two sites, not {length}')
    if physical is None:
        physical = default_physical(cat)
    bond = bond_leg(cat)
    sites = []
    for at in range(length):
        sites.append(site(cat, physical, None if at == 0 else bond,
                          None if at + 1 == length else bond, coupling))
    from tentorch.flatnets.mpo import MPO
    return MPO(sites, physical)
