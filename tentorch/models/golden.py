r'''
The golden chain: a chain of Fibonacci anyons with $H = -\sum_i P_i$, where $P_i$ projects the pair of
anyons at sites $i$ and $i+1$ onto the trivial total charge.

The chain is written over the charges $\sigma_i$ of the bonds of the anyon chain, which run from the
trivial charge at the left boundary to the trivial charge at the right one, and which take the
charges $\tau \otimes \cdots$ of the left block. A term changes only the bond charge $\sigma_j$, and
its amplitude is read off the $F$ symbol of the pair it projects,
$-\bar v_{\sigma_j'} v_{\sigma_j}$ with $v$ the trivial column of $F^{\sigma_{j-1}\tau\tau}_{\sigma_{j+1}}$,
so one term spans three consecutive bond charges.
'''

import numpy as np

from tentorch._ext import FusionCategory, FusionTree, Leg, Tensor, fibonacci, no_symmetry
from tentorch.symmetry import Sector
from tentorch.tensors.tree import entered

TRIVIAL, TAU = (0,), (1,)


def _outcomes(cat: FusionCategory, left: Sector, right: Sector) -> list[Sector]:
    '''The charges two charges fuse into.'''
    return [outcome.sector for outcome in cat.outcomes(left, right)]


def _vertex(cat: FusionCategory, left: Sector, right: Sector) -> dict[Sector, complex]:
    '''
    The amplitude of every charge the middle bond can carry, in the trivial channel of the pair.
    Args:
      cat: the Fibonacci category.
      left: the charge of the bond left of the pair.
      right: the charge of the bond right of the pair.
    Returns:
      The amplitude of each charge the middle bond takes, empty when the pair has no trivial channel.
    '''
    rows = [charge for charge in _outcomes(cat, left, TAU) if right in _outcomes(cat, charge, TAU)]
    columns = [charge for charge in _outcomes(cat, TAU, TAU) if right in _outcomes(cat, left, charge)]
    if TRIVIAL not in columns:
        return {}
    symbol = cat.F_symbol(left, TAU, TAU, right)
    return {charge: complex(symbol[rows.index(charge), columns.index(TRIVIAL)]) for charge in rows}


def _term(left: Sector, ket: Sector, bra: Sector, right: Sector) -> complex:
    '''The entry of minus the projector onto the trivial channel, from one bond charge to another.'''
    amplitude = _vertex(fibonacci, left, right)
    return -amplitude.get(bra, 0.0) * np.conj(amplitude.get(ket, 0.0))


def golden(anyons: int) -> 'MPO':
    '''
    The golden chain of `anyons` Fibonacci anyons.
    Args:
      anyons: the number of sites of the anyon chain, at least two.
    Returns:
      The operator over `anyons` bond charges, whose one site tensor serves every site.
    Raises:
      ValueError: when the chain is too short to carry a pair.
    '''
    from tentorch.networks import MPO
    if anyons < 2:
        raise ValueError(f'a golden chain needs two anyons, not {anyons}')
    length = anyons
    charge = {0: TRIVIAL, 1: TAU}
    physical = Leg(no_symmetry, [(0,)], (2,))
    states = [('start',), ('closed',)] + [('open', left) for left in (0, 1)]
    states += [('open2', left, ket, bra) for left in (0, 1) for ket in (0, 1) for bra in (0, 1)]
    copies = {state: at for at, state in enumerate(states)}
    table = {(0, copies[state]): state for state in states}
    bond = Leg(no_symmetry, [(0,)], (len(states),))
    one = Leg.trivial(1, no_symmetry)
    start = {(0, 0): ('start',)}
    end = {(0, 0): ('closed',)}

    def site(at: int, left_leg: Leg, right_leg: Leg, left_rows, right_rows) -> Tensor:
        '''One site of the operator, over the bond charges of the chain.'''
        first, last = at == 0, at == length - 1

        def entry(tree_out: FusionTree, copy_out: tuple[int, ...], tree_in: FusionTree,
                  copy_in: tuple[int, ...]) -> complex:
            opening = left_rows[(0, copy_out[0])]
            closing = right_rows[(0, copy_in[1])]
            out, into = copy_out[1], copy_in[0]
            if opening == ('start',):
                if closing == ('start',):
                    return 1.0 if out == into else 0.0
                if closing[0] == 'open':
                    return 1.0 if out == into == closing[1] else 0.0
                if closing[0] == 'open2':
                    return 1.0 if (first and closing[1] == 0
                                   and (closing[2], closing[3]) == (into, out)) else 0.0
                return 0.0
            if opening == ('closed',):
                return 1.0 if closing == ('closed',) and out == into else 0.0
            if opening[0] == 'open':
                if closing[0] != 'open2' or closing[1] != opening[1]:
                    return 0.0
                return 1.0 if (closing[2], closing[3]) == (into, out) else 0.0
            left, ket, bra = opening[1], opening[2], opening[3]
            if closing != ('closed',) or out != into:
                return 0.0
            return _term(charge[left], charge[ket], charge[bra], TRIVIAL if last else charge[out])

        return entered(no_symmetry, [left_leg, physical], [physical, right_leg], entry)

    sites = [site(0, one, bond, start, table)]
    sites += [site(at + 1, bond, bond, table, table) for at in range(length - 2)]
    sites.append(site(length - 1, bond, one, table, end))
    return MPO(sites, physical, no_symmetry, depth = 3)
