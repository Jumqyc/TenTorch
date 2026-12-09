'''The matrix product operator of the per-leg engine: one tensor per site.'''
from typing import Iterable, TYPE_CHECKING

from tentorch._ext import Leg, _engine

if TYPE_CHECKING:
    from tentorch._ext import FlatTensor as Tensor


class MPO:
    '''
    A matrix product operator over a chain of sites, over the legs `(bond, out, in, bond)`.

    Args:
      tensors: the site tensors.
      physical: the physical leg of one site.
    '''

    def __init__(self, tensors: Iterable[Tensor], physical: Leg) -> None:
        self.tensors = list(tensors)
        if not self.tensors:
            raise ValueError('An operator needs at least one site.')
        self.physical = physical

    @property
    def L(self) -> int:
        '''The number of sites.'''
        return len(self.tensors)

    def __len__(self) -> int:
        return self.L

    def __repr__(self) -> str:
        return f'MPO(L={self.L})'
