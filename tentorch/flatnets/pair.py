'''Pairwise contraction of per-leg tensors whose shared legs are read side by side.'''
from tentorch._ext import _engine


def join(left, left_leg: int, right, right_leg: int):
    '''
    Contract one leg of `left` with one of `right`, whatever sides the two are stored on.
    Args:
      left: the per-leg tensor to read from.
      left_leg: the leg of `left` the contraction sums.
      right: the other per-leg tensor.
      right_leg: the leg of `right` the contraction sums.
    Returns:
      The tensor over the remaining legs of `left` and then those of `right`.
    '''
    if left.legs[left_leg] != right.legs[right_leg]:
        raise ValueError('the two legs of a pair do not name one space')
    wanted = not right.above[right_leg]
    if left.above[left_leg] != wanted:
        # Read the summed leg from the side the pair needs; the layout stores a moved leg by its
        # dual, so the two stored legs then name the same index and pair directly.
        rest = [leg for leg in range(left.nlegs()) if leg != left_leg]
        above = [leg for leg in rest if left.above[leg]]
        below = [leg for leg in rest if not left.above[leg]]
        if wanted:
            above = above + [left_leg]
        else:
            below = below + [left_leg]
        left = _engine.flat_layout(left, above, below)
        left_leg = len(above) + len(below) - 1
    return _engine.flat_contract(left, right, [left_leg], [right_leg])
