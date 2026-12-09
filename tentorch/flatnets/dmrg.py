'''The two site density matrix renormalisation group of the per-leg engine.'''
from typing import Literal

import torch

from tentorch._ext import _engine
from tentorch.flatnets.heisenberg import default_physical, heisenberg
from tentorch.flatnets.lanczos import lanczos
from tentorch.flatnets.mps import MPS, identity


class DMRG:
    '''
    The two site density matrix renormalisation group of a chain, on the per-leg engine.

    Args:
      cat: the group of the chain.
      length: the number of sites.
      max_bond_dim: the multiplets kept on every bond.
      svd_tol: the singular values at or below it are dropped.
      n_iter: the Krylov steps of every window.
      seed: the seed of the starting state.
    '''

    def __init__(self, cat, length: int, max_bond_dim: int = 50, svd_tol: float = 1e-14,
                 n_iter: int = 5, seed: int = 0) -> None:
        self.cat = cat
        self.length = length
        self.max_bond_dim = max_bond_dim
        self.svd_tol = svd_tol
        self.n_iter = n_iter
        self.physical = default_physical(cat)
        self.operator = heisenberg(cat, length, 1.0, self.physical)
        self.state = MPS.random(cat, self.physical, length, None, 2, seed)
        self.left: dict = {}
        self.right: dict = {}

    @property
    def L(self) -> int:
        return self.length

    @property
    def center(self) -> int:
        return self.state.center

    def _advance_left(self, left, at: int):
        '''The environment of the cut `at + 1`, from the one at `at`.'''
        ket = self.state.tensors[at]
        site = self.operator.tensors[at]
        return _engine.flat_einsum('AIe,ePk,aqB,IqPJ->Bjk',
                                   [left, ket, _engine.flat_conj(ket), site])

    def _advance_right(self, right, at: int):
        '''The environment of the cut `at`, from the one at `at + 1`.'''
        ket = self.state.tensors[at]
        site = self.operator.tensors[at]
        return _engine.flat_einsum('bVK,nPK,eqb,WQpV->eWN',
                                   [right, _engine.flat_conj(ket), ket, site])

    def cache_environments(self) -> None:
        '''Rebuild both environment sets from the current state.'''
        self.left = {0: identity(self.cat, self.state.tensors[0].legs[0],
                                 self.operator.tensors[0].legs[0], left = True)}
        self.right = {self.L: identity(self.cat, self.state.tensors[-1].legs[2],
                                       self.operator.tensors[-1].legs[3], left = False)}
        for at in range(self.L - 1, 0, -1):
            self.right[at] = self._advance_right(self.right[at + 1], at)

    def action(self, vector):
        '''The Hamiltonian of the window applied to a two site tensor.'''
        at = self.center
        return _engine.flat_einsum('AIe,ePk,kur,IqPJ,Jtus,Bsr->AQTb',
                                   [self.left[at], self.state.tensors[at],
                                    self.state.tensors[at + 1], self.operator.tensors[at],
                                    self.operator.tensors[at + 1], self.right[at + 2]])

    def update(self, direction: Literal['left', 'right']) -> tuple[float, float]:
        '''One window: the Krylov ground state of the two sites, then the split that truncates it.'''
        at = self.center
        first, second = self.state.tensors[at], self.state.tensors[at + 1]
        two = _engine.flat_contract(first, second, [2], [0])
        energy, vector = lanczos(self.action, two, self.n_iter)
        factor = 2 if direction == 'right' else 1
        left, values, right = _engine.flat_svd(vector, [0, 1], self.max_bond_dim, self.svd_tol,
                                               factor)
        # The split leaves the bond first; a site reads (bond, physical, bond), so the two factors
        # are read that way: the new bond goes below on the left factor and below on the right one.
        self.state.tensors[at] = _engine.flat_layout(left, [0, 1], [2])
        self.state.tensors[at + 1] = _engine.flat_layout(right, [0, 1], [2])
        self.state.center = at + 1 if direction == 'right' else at
        self.state.normalize()
        kept = float((values.abs() ** 2).sum())
        return energy, max(0.0, 1.0 - kept)

    def sweep(self) -> tuple[float, float]:
        '''One right pass that grows the left environments, then a left pass for the right ones.'''
        self.state.move_center(0)
        self.cache_environments()
        energy, discarded = 0.0, 0.0
        for at in range(self.L - 1):
            energy, lost = self.update('right')
            discarded = max(discarded, lost)
            if at < self.L - 2:
                self.left[at + 1] = self._advance_left(self.left[at], at)
        self.state.move_center(self.L - 2)
        self.right[self.L - 1] = self._advance_right(self.right[self.L], self.L - 1)
        for at in range(self.L - 3, -1, -1):
            self.state.move_center(at)
            energy, lost = self.update('left')
            discarded = max(discarded, lost)
            if at > 0:
                self.right[at + 1] = self._advance_right(self.right[at + 2], at + 1)
        return energy, discarded

    def energy(self) -> complex:
        '''The expectation value of the operator in the state.'''
        return self.state.expectation(self.operator)


def dmrg(cat, length: int, max_bond_dim: int = 50, num_sweeps: int = 6, n_iter: int = 5):
    '''Run the sweeps and return the driver.'''
    driver = DMRG(cat, length, max_bond_dim = max_bond_dim, n_iter = n_iter)
    for _ in range(num_sweeps):
        driver.sweep()
    return driver
