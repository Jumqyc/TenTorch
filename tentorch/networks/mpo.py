from typing import Iterator, Optional, Sequence

import torch

from tentorch._ext import FusionTree, Leg, Tensor, window_chain, svd
from tentorch.symmetry import FusionCategory, Sector
from tentorch.tensors.tree import entered



class MPO:
    '''
    A matrix product operator over a chain of sites.
    Args:
      sites: the site tensors, each over the codomain (bond left, out) and the domain (in, bond
        right).
      physical: the physical leg of one site, shared by every site.
      cat: the category of the legs.
      sector: the total charge of the operator, the trivial charge when it is None.
      dtype: the scalar type, the type of the category when it is None.
      device: the device, the device of the category when it is None.
      depth: the number of sites one term of the operator spans.
    Raises:
      ValueError: when no site is given, or when a site does not have four legs.
    '''

    def __init__(self,
                 sites: Sequence[Tensor],
                 physical: Leg,
                 cat: FusionCategory,
                 sector: Optional[Sector] = None,
                 dtype = None,
                 device = None,
                 depth: int = 2) -> None:
        self.tensors = list(sites)
        if not self.tensors:
            raise ValueError('an operator needs at least one site')
        for at, site in enumerate(self.tensors):
            if site.nlegs() != 4:
                raise ValueError(f'site {at} has {site.nlegs()} legs, not the four of an operator')
        self.L = len(self.tensors)
        self.cat = cat
        self.physical = physical
        self.sector = cat.trivial() if sector is None else sector
        self.depth = depth
        self.dtype = cat.dtype if dtype is None else dtype
        self.device = cat.device if device is None else device
        self.bond_dim = [site.codomain[0].multiplets() for site in self.tensors]
        self.bond_dim.append(self.tensors[-1].domain[1].multiplets())

    @property
    def physical_dim(self) -> int:
        '''
        The number of states of one physical leg.
        Returns:
          The sum of the multiplicities of the leg, which is its number of rows in a block.
        '''
        return sum(self.physical.multiplicity(block) for block in range(self.physical.nblocks()))

    def __len__(self) -> int:
        '''
        The number of sites.
        Returns:
          The length of the chain.
        '''
        return self.L

    def __iter__(self) -> Iterator[Tensor]:
        '''
        The site tensors.
        Returns:
          An iterator over the chain.
        '''
        return iter(self.tensors)

    def __getitem__(self, at: int) -> Tensor:
        '''
        One site tensor.
        Args:
          at: the position of the site.
        Returns:
          The site tensor.
        '''
        return self.tensors[at]

    def __repr__(self) -> str:
        '''
        A line naming the chain.
        Returns:
          The description.
        '''
        return (f'MPO(L={self.L}, physical_dim={self.physical_dim}, '
                f'bond_dim={self.bond_dim[1: self.L]})')


class Hamiltonian:
    r'''
    The sum of one window operator over every window of a chain, built into a matrix product operator.

    The operator is given whole over its window, either as a projector or as a product of single site
    operators that `add_couplings` first reads into the same window operator:

    $$H = c \sum_i O_i O_{i+1} \cdots O_{i+k-1}$$

    `build()` reads the window operator as a dense array graded by the charges of the physical leg and
    takes the operator Schmidt decomposition of every cut, so the virtual leg of the operator carries
    the rows of that decomposition with the charges they transfer.
    Args:
      cat: the category of the legs.
      physical: the physical leg of one site.
      length: the number of sites.
    Raises:
      ValueError: when the chain has no site.
    '''

    def __init__(self, cat: FusionCategory, physical: Leg, length: int) -> None:
        if length < 1:
            raise ValueError(f'a chain needs at least one site, not {length}')
        self.cat = cat
        self.physical = physical
        self.length = length
        self.window: Optional[Tensor] = None

    @property
    def depth(self) -> int:
        '''
        The number of sites the window spans.
        Returns:
          The length of the window, one when no window is added yet.
        '''
        return 1 if self.window is None else self.window.nlegs() // 2

    def add_projector(self, window: Tensor, coupling: complex = 1.0) -> None:
        '''
        Add a window operator, given whole over the sites of its window.
        Args:
          window: the operator over the sites of the window, with the `out` leg of every site on the
            codomain and the `in` leg of every site on the domain, in the order of the sites; it must
            conserve the total charge.
          coupling: the coefficient in front of the operator.
        Raises:
          ValueError: when the window is wider than the chain, does not have two legs per site, does
            not conserve the charge, or does not have the depth of the window already added.
        '''
        depth = window.nlegs() // 2
        if window.nlegs() % 2 or depth > self.length:
            raise ValueError(f'a chain of {self.length} sites cannot hold a window of '
                             f'{window.nlegs()} legs')
        if depth < 1:
            raise ValueError('a coupling needs at least one site')
        if window.qtotal != self.cat.trivial():
            raise ValueError(f'a coupling conserves the charge, not moves it by {window.qtotal}')
        if self.window is None:
            self.window = window * coupling
            return
        if self.window.legs() != window.legs():
            raise ValueError('a chain carries one window, and the windows added do not agree')
        self.window += window * coupling

    def add_couplings(self, operators: Tensor | Sequence[Tensor], coupling: complex = 1.0) -> None:
        '''
        Add one coupling: a product of single site operators, read into the window operator.
        Args:
          operators: the operators of the window, one per site, in the order of the sites; each over
            the codomain (out) and the domain (in) of one physical leg, conserving the charge. A
            single operator is a window of one site.
          coupling: the coefficient in front of the product.
        Raises:
          ValueError: when the window is empty or wider than the chain, or when an operator does not
            have two legs.
        '''
        window = (operators,) if isinstance(operators, Tensor) else tuple(operators)
        if not window:
            raise ValueError('a coupling needs at least one operator')
        if len(window) > self.length:
            raise ValueError(f'a chain of {self.length} sites cannot hold a window of {len(window)}')
        tables = [self._entries(tensor) for tensor in window]
        depth = len(window)

        def entry(tree_out: FusionTree, copy_out: tuple[int, ...], tree_in: FusionTree,
                  copy_in: tuple[int, ...]) -> complex:
            '''The product of the single site entries at one pair of trees.'''
            total = 1.0
            for at, table in enumerate(tables):
                total *= table.get((tree_out.sectors[at], copy_out[at],
                                    tree_in.sectors[at], copy_in[at]), 0.0)
            return total

        self.add_projector(entered(self.cat, [self.physical] * depth, [self.physical] * depth, entry),
                           coupling)

    def _identity(self) -> MPO:
        '''
        The identity operator of the chain.
        Returns:
          The operator, whose one site tensor is repeated along the chain.
        '''
        one = Leg.trivial(1, self.cat)

        def entry(tree_out: FusionTree, copy_out: tuple[int, ...], tree_in: FusionTree,
                  copy_in: tuple[int, ...]) -> float:
            '''One on the entries the two sides share, zero on the others: the charge goes through
            both the physical leg and the virtual one, so a bond that carries more than one sector
            has to keep the one it came in on.'''
            same_physical = (tree_out.sectors[1] == tree_in.sectors[0]
                             and copy_out[1] == copy_in[0])
            same_virtual = (tree_out.sectors[0] == tree_in.sectors[1]
                            and copy_out[0] == copy_in[1])
            return 1.0 if (same_physical and same_virtual) else 0.0

        site = entered(self.cat, [one, self.physical], [self.physical, one], entry)
        return MPO([site] * self.length, self.physical, self.cat)

    def build(self) -> MPO:
        '''
        Build the operator.
        Returns:
          The matrix product operator of the window added so far, the identity when none is.
        '''
        if self.window is None:
            return self._identity()
        chain = window_chain(self.window)
        sites = [chain.head] + [chain.middle] * (self.length - 2) + [chain.tail]
        return MPO(sites, self.physical, self.cat, depth = 2)
