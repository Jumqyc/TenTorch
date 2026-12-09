'''The two site driver of the per-leg engine: the Heisenberg energies it reaches.

The reference values are the tree engine's, which matches exact diagonalisation on these lengths.
'''
import pytest

from tentorch import u1
from tentorch.flatnets.dmrg import DMRG

REFERENCE = {
    2: -0.75,
    4: -1.6160254037844388,
    6: -2.4935771338879262,
    8: -3.3749325986878898,
}


@pytest.mark.parametrize('length', sorted(REFERENCE))
def test_the_energy_matches_the_reference(length):
    '''A chain whose bond is not truncated reaches the reference energy of its length.'''
    driver = DMRG(u1, length, max_bond_dim = 64, n_iter = 5)
    for _ in range(8):
        driver.sweep()
    assert abs(driver.energy().real - REFERENCE[length]) < 1e-10


def test_the_last_window_energy_is_the_state_energy():
    '''Once a sweep settles, the window the driver optimised carries the state's energy.'''
    driver = DMRG(u1, 6, max_bond_dim = 64, n_iter = 5)
    energy = 0.0
    for _ in range(8):
        energy, _ = driver.sweep()
    assert abs(energy - driver.energy().real) < 1e-10


def test_the_truncated_bond_is_variational():
    '''A smaller bond cannot beat the larger one.'''
    small = DMRG(u1, 8, max_bond_dim = 2, n_iter = 5)
    for _ in range(8):
        small.sweep()
    large = DMRG(u1, 8, max_bond_dim = 32, n_iter = 5)
    for _ in range(8):
        large.sweep()
    assert small.energy().real > large.energy().real - 1e-10
