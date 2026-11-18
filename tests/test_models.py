'''The models: one window operator turned into a matrix product operator, and the energies it must
reproduce for the Heisenberg, the AKLT and the ULS chain against exact diagonalisation.'''
import pytest
import torch

from tentorch import DMRG, Leg, Model, MPO, Tensor, u1

from tentorch.networks import Hamiltonian
from tentorch.tensors.tree import entered


def spin_one() -> Leg:
    '''The physical leg of a spin one site, whose blocks carry the three magnetisations.'''
    return Leg(u1, [(2,), (0,), (-2,)], (1, 1, 1))


def two_site() -> torch.Tensor:
    '''The operator $\\vec S \\cdot \\vec S$ of two spin one sites over the basis of the physical leg.'''
    size = 3
    sz = torch.diag(torch.tensor([1.0, 0.0, -1.0], dtype = torch.complex128))
    sp = torch.zeros((size, size), dtype = torch.complex128)
    sm = torch.zeros((size, size), dtype = torch.complex128)
    sp[0, 1] = sp[1, 2] = 2 ** 0.5
    sm[1, 0] = sm[2, 1] = 2 ** 0.5
    return (torch.einsum('ab,cd->acbd', sz, sz) + 0.5 * torch.einsum('ab,cd->acbd', sp, sm)
            + 0.5 * torch.einsum('ab,cd->acbd', sm, sp))


def polynomial(matrix: torch.Tensor) -> dict[str, torch.Tensor]:
    '''The three projectors of two spin one sites, written as polynomials of $\\vec S \\cdot \\vec S$.'''
    size = matrix.shape[0]
    eye = torch.eye(size, dtype = matrix.dtype)
    return {
        'aklt': ((matrix + 2 * eye) @ (matrix + eye)) / 6,
        'uls': -((matrix + 2 * eye) @ (matrix - eye)) / 2,
        'singlet': ((matrix + eye) @ (matrix - eye)) / 3,
    }


def exact_energy(local: torch.Tensor, length: int) -> float:
    '''The ground energy of the sum of `local` over the bonds of an open chain of `length` sites.'''
    size = round(local.shape[0] ** 0.5)
    eye = torch.eye(size, dtype = local.dtype)
    total = torch.zeros((size ** length, size ** length), dtype = local.dtype)
    for bond in range(length - 1):
        matrix, site = torch.eye(1, dtype = local.dtype), 0
        while site < length:
            if site == bond:
                matrix, site = torch.kron(matrix, local), site + 2
            else:
                matrix, site = torch.kron(matrix, eye), site + 1
        total += matrix
    return float(torch.linalg.eigvalsh(total)[0])


def window(physical: Leg, local: torch.Tensor) -> Tensor:
    '''The two site operator `local`, given whole over the physical legs of both sites.'''
    order = [physical.sector(block) for block in range(physical.nblocks())]
    size = len(order)

    def entry(tree_out, copy_out, tree_in, copy_in):
        '''The matrix element of the operator at one pair of trees.'''
        row = order.index(tree_out.sectors[0]) * size + order.index(tree_out.sectors[1])
        column = order.index(tree_in.sectors[0]) * size + order.index(tree_in.sectors[1])
        return local[row, column].item()

    return entered(u1, [physical, physical], [physical, physical], entry)


def operator(physical: Leg, length: int, local: torch.Tensor) -> MPO:
    '''The sum of `local` over the bonds of the chain, from the window operator of one bond.'''
    chain = Hamiltonian(u1, physical, length)
    chain.add_projector(window(physical, local))
    return chain.build()


def energy(physical: Leg, length: int, local: torch.Tensor, bond: int = 64) -> float:
    '''The energy the two site DMRG reaches for the sum of `local` over the bonds of the chain.'''
    model = Model(length = length, cat = u1, physical = physical)
    model.operator = operator(physical, length, local)
    driver = DMRG(model, max_bond_dim = bond, n_iter = 10)
    driver.run(num_sweeps = 4, verbose = False)
    return driver.energy().real


@pytest.mark.parametrize('length', [2, 4, 6])
def test_the_generator_reproduces_a_sum_of_local_terms(length):
    '''An operator of the form $\\sum_i h_i$ must give the energy exact diagonalisation gives.'''
    local = two_site().reshape(9, 9)
    assert abs(energy(spin_one(), length, local) - exact_energy(local, length)) < 1e-8


@pytest.mark.parametrize('length', [2, 4, 6])
def test_the_aklt_operator_annihilates_its_ground_state(length):
    '''$H = \\sum_i P_2$ has the valence bond state as a ground state of energy zero.'''
    local = polynomial(two_site().reshape(9, 9))['aklt']
    assert abs(exact_energy(local, length)) < 1e-10
    assert abs(energy(spin_one(), length, local)) < 1e-8


@pytest.mark.parametrize('length', [4, 6])
@pytest.mark.parametrize('name', ['uls', 'singlet'])
def test_the_projector_chains_reach_their_exact_energy(name, length):
    '''The sums of the triplet and of the singlet projectors must match exact diagonalisation.'''
    local = polynomial(two_site().reshape(9, 9))[name]
    assert abs(energy(spin_one(), length, local) - exact_energy(local, length)) < 1e-8


