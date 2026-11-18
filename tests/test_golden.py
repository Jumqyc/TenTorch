'''The golden chain: a chain of Fibonacci anyons with $H = -\\sum_i P_i$, where $P_i$ projects the
pair at sites $i$ and $i+1$ onto the trivial total charge.'''
import itertools

import pytest
import torch

from tentorch import DMRG, Model
from tentorch._ext import fibonacci
from tentorch.models.golden import golden

TRIVIAL, TAU = (0,), (1,)


def exact_energy(anyons: int) -> float:
    '''
    The ground energy of the golden chain, from its dense matrix over the bond charges.
    Args:
      anyons: the number of sites of the anyon chain.
    Returns:
      The lowest eigenvalue of $-\\sum_i P_i$ in the bond charge basis.
    '''
    def outcomes(left, right):
        '''The charges two charges fuse into.'''
        return [outcome.sector for outcome in fibonacci.outcomes(left, right)]

    basis = []
    for body in itertools.product([TRIVIAL, TAU], repeat = anyons - 1):
        sigma = (TRIVIAL,) + body + (TRIVIAL,)
        if all(sigma[at] in outcomes(sigma[at - 1], TAU) for at in range(1, anyons + 1)):
            basis.append(sigma)
    index = {sigma: at for at, sigma in enumerate(basis)}
    matrix = torch.zeros(len(basis), len(basis), dtype = torch.complex128)
    for column, sigma in enumerate(basis):
        for site in range(1, anyons):
            left, right = sigma[site - 1], sigma[site + 1]
            rows = [charge for charge in outcomes(left, TAU) if right in outcomes(charge, TAU)]
            columns = [charge for charge in outcomes(TAU, TAU) if right in outcomes(left, charge)]
            if TRIVIAL not in columns or sigma[site] not in rows:
                continue
            symbol = fibonacci.F_symbol(left, TAU, TAU, right)
            vector = [complex(symbol[rows.index(charge), columns.index(TRIVIAL)]) for charge in rows]
            here = rows.index(sigma[site])
            for row, new in enumerate(rows):
                target = sigma[:site] + (new,) + sigma[site + 1:]
                if target in index:
                    matrix[index[target], column] -= vector[row] * vector[here].conjugate()
    return float(torch.linalg.eigvalsh(matrix)[0])


@pytest.mark.parametrize('anyons', [4, 6, 8])
def test_the_golden_chain_reaches_its_exact_energy(anyons):
    '''The chain of Fibonacci anyons must reach the energy of its bond charge matrix.'''
    operator = golden(anyons)
    model = Model(anyons, cat = operator.cat, physical = operator.physical, operator = operator)
    driver = DMRG(model, max_bond_dim = 32, n_iter = 20)
    driver.run(num_sweeps = 8, verbose = False)
    assert abs(driver.energy().real - exact_energy(anyons)) < 1e-8
