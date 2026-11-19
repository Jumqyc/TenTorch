'''The chain operator of a two site window, with the window's own bond on the chain's bond.

`Hamiltonian` reads a window into a chain of site tensors.  Its bond has to carry the channels the
window's own bond carries: a charge whose fusion has two outcomes transfers both across a cut, and a
bond of one charge per channel cannot hold them.  Here the window is split once, and the chain's
bond is the window's bond plus two copies of the trivial charge, one for the part of the chain the
window has not reached and one for the part behind it.
'''
from tentorch._ext import Leg, Tensor, svd
from tentorch.symmetry import FusionCategory
from tentorch.tensors.tree import entered, rows


def _entries(cat: FusionCategory, tensor: Tensor) -> dict:
    '''
    Every entry of a tensor, keyed by the sectors and the copies of both sides.
    Args:
      cat: the category.
      tensor: the tensor.
    Returns:
      A map from `((codomain sectors), (codomain copies), (domain sectors), (domain copies))` to
      the entry.
    '''
    codomain, domain, charge, data = tensor.to_tuple()
    table = {}
    for key, block in data.items():
        for row, (tree_out, copy_out) in enumerate(rows(cat, codomain, key.codomain)):
            for column, (tree_in, copy_in) in enumerate(rows(cat, domain, key.domain)):
                table[(tuple(tree_out.sectors), copy_out, tuple(tree_in.sectors), copy_in)] = \
                    complex(block[row, column])
    return table


def _bond(cat: FusionCategory, window: Leg) -> tuple[Leg, int, int]:
    '''
    The chain bond: the window's channels, then one copy of the trivial charge before and after it.
    Args:
      cat: the category.
      window: the bond of the window.
    Returns:
      The bond, the copy that stands before the window, and the copy that stands behind it.
    '''
    sectors = list(window.sectors)
    copies = list(window.multiplicities)
    trivial = cat.trivial()
    if trivial in sectors:
        at = sectors.index(trivial)
    else:
        at = len(sectors)
        sectors.append(trivial)
        copies.append(0)
    copies[at] += 2
    return Leg(cat, sectors, tuple(copies)), copies[at] - 2, copies[at] - 1


def chain_of_window(cat: FusionCategory, physical: Leg, window: Tensor,
                    length: int) -> list[Tensor]:
    '''
    The site tensors of the chain that places a two site window on every bond.
    Args:
      cat: the category.
      physical: the physical leg of one site.
      window: the operator over the codomain (out) and the domain (in) of two sites, of trivial
        charge.
      length: the number of sites of the chain.
    Returns:
      The head, the middle and the tail site tensor: the head over the codomain `(before, out)` and
      the domain `(in, bond)`, the middle over `(bond, out)` and `(in, bond)`, the tail over
      `(bond, out)` and `(in, after)`.
    Raises:
      ValueError: when the window does not have four legs, or the chain is shorter than two sites.
    '''
    if window.nlegs() != 4:
        raise ValueError(f'a window of two sites has four legs, not {window.nlegs()}')
    if length < 2:
        raise ValueError(f'a chain that carries a window needs two sites, not {length}')
    folded = window.transpose([0, 2], [1, 3])
    left, values, right = svd(folded, [0, 1], absorb = 2)
    # left: (out | in, bond); right: (bond | out, in)
    window_bond = left.domain[0]
    first = _entries(cat, left.transpose([0], [1, 2]))
    second = _entries(cat, right.transpose([0, 1], [2]))
    bond, before, after = _bond(cat, window_bond)
    trivial = cat.trivial()
    plain = Leg.trivial(1, cat)

    def carried(channel: tuple) -> bool:
        '''Whether a channel is one the window's bond carries, and not one of the two end charges.'''
        sector, copy = channel
        if sector not in window_bond.sectors:
            return False
        return copy < window_bond.multiplicities[window_bond.sectors.index(sector)]

    def open_window(out, out_copy, into, in_copy, channel) -> complex:
        '''The entry of the window's left half on one channel.'''
        return first.get(((out,), (out_copy,), (into, channel[0]), (in_copy, channel[1])), 0.0)

    def close_window(out, out_copy, into, in_copy, channel) -> complex:
        '''The entry of the window's right half on one channel.'''
        return second.get(((channel[0], into), (channel[1], in_copy), (out,), (out_copy,)), 0.0)

    def site(opens: bool, closes: bool, left_plain: bool, right_plain: bool):
        '''
        One site tensor of the chain.
        Args:
          opens: whether the site may start a window.
          closes: whether the site may close one.
          left_plain: whether the left bond is the boundary, which stands before the window.
          right_plain: whether the right bond is the boundary, which stands behind it.
        Returns:
          The tensor, over the codomain `(left, out)` and the domain `(in, right)`.
        '''
        def entry(tree_out, copy_out, tree_in, copy_in):
            out, into = tree_out.sectors[1], tree_in.sectors[0]
            out_copy, in_copy = copy_out[1], copy_in[0]
            incoming = (trivial, before) if left_plain else (tree_out.sectors[0], copy_out[0])
            outgoing = (trivial, after) if right_plain else (tree_in.sectors[1], copy_in[1])
            if incoming == (trivial, before):
                if outgoing == (trivial, before) and opens:
                    return 1.0 if (out == into and out_copy == in_copy) else 0.0
                if carried(outgoing) and opens:
                    return open_window(out, out_copy, into, in_copy, outgoing)
                return 0.0
            if carried(incoming) and closes:
                if outgoing == (trivial, after):
                    return close_window(out, out_copy, into, in_copy, incoming)
                return 0.0
            if incoming == (trivial, after) and outgoing == (trivial, after):
                return 1.0 if (out == into and out_copy == in_copy) else 0.0
            return 0.0

        left = plain if left_plain else bond
        right = plain if right_plain else bond
        return entered(cat, [left, physical], [physical, right], entry)

    head = site(True, False, True, False)
    middle = site(True, True, False, False)
    tail = site(False, True, False, True)
    return [head] + [middle] * (length - 2) + [tail]
