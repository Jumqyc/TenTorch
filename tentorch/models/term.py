'''The operator Schmidt decomposition that turns a window operator into an operator of the chain.'''
import torch

from tentorch._ext import FusionCategory, FusionTree, Leg, Tensor, contract
from tentorch.networks.mpo import MPO
from tentorch.tensors.tree import entered

# What a row of the virtual leg holds: nothing opened yet, nothing may open any more, or the row of
# the operator Schmidt decomposition the cut carries.
START, CLOSED = 'start', 'closed'


def automaton(cat: FusionCategory, physical: Leg, length: int,
              term: torch.Tensor, coupling: complex = 1.0) -> MPO:
    r'''
    The sum of one operator over a window of consecutive sites, as a matrix product operator whose
    virtual leg carries the rows of the operator Schmidt decomposition of `term` at every cut.
    Args:
      cat: the category of the legs.
      physical: the physical leg of one site, with one copy per sector.
      length: the number of sites.
      term: the operator over the window, in shape `(out, ..., out, in, ..., in)` with one `out` and
        one `in` per site of the window, over the basis of the physical leg, block `b` carrying the
        sector of that block; it must conserve the total charge.
      coupling: the coefficient of every term.
    Returns:
      The operator, whose virtual leg holds one row per simple term of the operator Schmidt
        decomposition of `term` at every cut, labelled by the charge that row transfers across the
        cut and by the cut it stands at.
    Raises:
      ValueError: when the window is shorter than two sites or longer than the chain, or when two
        charges fuse into more than one outcome.
    '''
    depth = term.ndim // 2
    if term.ndim % 2 or depth < 2:
        raise ValueError(f'a term needs an even number of legs, at least two, not {term.ndim}')
    if length < depth:
        raise ValueError(f'a chain of {length} sites cannot hold a term over {depth} sites')
    placed = [(physical.sector(block), copy) for block in range(physical.nblocks())
              for copy in range(physical.multiplicity(block))]
    charges = [sector for sector, _ in placed]
    size = len(placed)
    where = {pair: at for at, pair in enumerate(placed)}

    def combine(first: Sector, second: Sector) -> Sector:
        '''The charge two charges fuse into, when there is exactly one.'''
        outcomes = cat.outcomes(first, second)
        if len(outcomes) != 1:
            raise ValueError(f'the charges {first} and {second} fuse into {len(outcomes)} '
                             f'charges, not one')
        return outcomes[0].sector

    def transfer(out: int, into: int) -> Sector:
        '''The charge the pair of physical states carries across the cut to its right.'''
        return combine(charges[out], cat.dual(charges[into]))

    # One row of the operator per pair of physical states, cut into the sites of the window; the
    # singular vectors of every cut become the rows of the virtual leg at that cut.
    order = [axis for at in range(depth) for axis in (at, depth + at)]
    current = term.permute(*order).reshape(size * size, -1)
    rows = [transfer(out, into) for out in range(size) for into in range(size)]
    factors, bonds, left = [], [], 1
    for cut in range(depth - 1):
        pieces = []
        for charge in sorted(set(rows)):
            picked = [at for at, label in enumerate(rows) if label == charge]
            vectors, values, conjugate = torch.linalg.svd(current[picked], full_matrices = False)
            keep = [at for at in range(values.shape[0])
                    if values[at].abs() > 1e-12 * values.abs().max()]
            pieces.append((charge, picked, vectors[:, keep],
                           conjugate[keep] * values[keep][:, None]))
        total = sum(piece[2].shape[1] for piece in pieces)
        factor = torch.zeros((left, size, size, total), dtype = current.dtype)
        labels, offset = [], 0
        for charge, picked, vectors, _ in pieces:
            for position in range(vectors.shape[1]):
                labels.append((charge, cut + 1, offset + position))
                for row, source in enumerate(picked):
                    bond, remainder = divmod(source, size * size)
                    out, into = divmod(remainder, size)
                    factor[bond, out, into, offset + position] = vectors[row, position]
            offset += vectors.shape[1]
        factors.append(factor)
        bonds.append(labels)
        # The rows of the next cut are the rows just kept, times the physical pair of the site that
        # follows: the contraction of the operator network walks along the sites in that order.
        current = torch.cat([piece[3] for piece in pieces], dim = 0)
        current = current.reshape(total * size * size, -1)
        rows = [combine(labels[at // (size * size)][0],
                        transfer(*divmod(at % (size * size), size)))
                for at in range(total * size * size)]
        left = total
    factors.append(current.reshape(left, size, size) * coupling)

    # The virtual leg of one cut holds the rows of every cut, so one site tensor serves every stage
    # of the window; a row is named by the cut it stands at and the row of that cut it carries.
    sectors = sorted({cat.trivial()} | {charge for labels in bonds for charge, _, _ in labels})
    copies, table = [], {}
    for sector in sectors:
        offset = 0
        if sector == cat.trivial():
            table[(sector, 0)], table[(sector, 1)] = START, CLOSED
            offset = 2
        count = 0
        for labels in bonds:
            for charge, stage, position in labels:
                if charge == sector:
                    table[(sector, offset + count)] = (stage, position)
                    count += 1
        copies.append(offset + count)
    bond = Leg(cat, sectors, tuple(copies))

    def site(left_leg: Leg, right_leg: Leg,
             left_rows: dict[tuple[Sector, int], object],
             right_rows: dict[tuple[Sector, int], object]) -> Tensor:
        '''
        One site of the operator, opening a term on its right and closing one on its left.
        Args:
          left: the virtual leg of the cut to the left.
          right: the virtual leg of the cut to the right.
          left_rows: what each row of the left virtual leg stands for.
          right_rows: what each row of the right virtual leg stands for.
        Returns:
          The tensor, over the codomain `(virtual, out)` and the domain `(in, virtual)`.
        '''
        def entry(tree_out: FusionTree, copy_out: tuple[int, ...], tree_in: FusionTree,
                  copy_in: tuple[int, ...]) -> complex:
            opening = left_rows[(tree_out.sectors[0], copy_out[0])]
            closing = right_rows[(tree_in.sectors[1], copy_in[1])]
            out = where[(tree_out.sectors[1], copy_out[1])]
            into = where[(tree_in.sectors[0], copy_in[0])]
            same = out == into
            if opening is START:
                if closing is START:
                    return 1.0 if same else 0.0
                if closing is CLOSED or closing[0] != 1:
                    return 0.0
                return complex(factors[0][0, out, into, closing[1]])
            if opening is CLOSED:
                return 1.0 if closing is CLOSED and same else 0.0
            stage, position = opening
            if closing is CLOSED:
                return (complex(factors[stage][position, out, into])
                        if stage == depth - 1 else 0.0)
            if closing[0] != stage + 1 or stage == depth - 1:
                return 0.0
            return complex(factors[stage][position, out, into, closing[1]])

        return entered(cat, [left_leg, physical], [physical, right_leg], entry)

    one = Leg.trivial(1, cat)
    beginning = {(one.sector(0), 0): START}
    end = {(one.sector(0), 0): CLOSED}
    sites = [site(one, bond, beginning, table)]
    sites += [site(bond, bond, table, table) for _ in range(length - 2)]
    sites.append(site(bond, one, table, end))
    return MPO(sites, physical, cat, depth = depth)
