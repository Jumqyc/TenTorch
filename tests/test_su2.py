'''The non-abelian groups: the vertex a group states, the tree basis built from it, and the
operations that have to agree with the algebra.

Nothing here needs a dense readout of the whole tensor: the vertex carries the normalisation the
tree basis is built on, and every recoupling the engine applies has to make the contractions
associative, which is the same statement as the associator being consistent with the vertices.
'''
import pytest
import torch

from tentorch import Leg, MPS, contract, is_close, su2, su3, svd
from tentorch._ext import Tensor, domain_legs
from tentorch.networks import Hamiltonian


def _leg(cat, sectors):
    '''A leg with one multiplet per sector.'''
    return Leg(cat, sectors, [1] * len(sectors))


@pytest.mark.parametrize('cat, a, b, c', [
    (su2, (2,), (2,), (0,)),
    (su2, (2,), (2,), (2,)),
    (su2, (2,), (2,), (4,)),
    (su2, (4,), (2,), (2,)),
    (su3, (1, 0), (0, 1), (0, 0)),
    (su3, (1, 1), (1, 1), (1, 1)),
])
def test_a_vertex_is_the_isometry_the_tree_basis_assumes(cat, a, b, c):
    '''Every copy of C^c_ab has squared norm d_c, which is what makes a tree's norm d_root.'''
    multiplicity = cat.n_symbol(a, b, c)
    assert multiplicity >= 1
    for copy in range(multiplicity):
        vertex = cat.clebsch_gordan(a, b, c, copy)
        assert vertex.shape == (int(cat.q_dim(a)), int(cat.q_dim(b)), int(cat.q_dim(c)))
        assert float((vertex.abs() ** 2).sum()) == pytest.approx(cat.q_dim(c), rel = 1e-12)


@pytest.mark.parametrize('cat, a, b, c', [(su2, (2,), (2,), (2,)), (su3, (1, 1), (1, 1), (1, 1))])
def test_the_vertices_of_one_triple_are_orthogonal(cat, a, b, c):
    '''Two different copies of the same vertex are orthogonal, so the copies are a basis.'''
    multiplicity = cat.n_symbol(a, b, c)
    for one in range(multiplicity):
        for other in range(multiplicity):
            inner = (cat.clebsch_gordan(a, b, c, one).conj()
                     * cat.clebsch_gordan(a, b, c, other)).sum()
            expected = cat.q_dim(c) if one == other else 0.0
            assert complex(inner) == pytest.approx(expected, abs = 1e-12)


def test_a_contraction_is_associative():
    '''Contracting three tensors left first or right first gives the same product, on a group
    whose fusion carries multiplicities.'''
    for cat, sector in ((su2, (2,)), (su3, (1, 1))):
        torch.manual_seed(1)
        leg = _leg(cat, [cat.trivial(), sector])
        a = Tensor.random(cat, [leg], [leg], cat.trivial())
        b = Tensor.random(cat, [leg], [leg], cat.trivial())
        c = Tensor.random(cat, [leg], [leg], cat.trivial())
        left = contract(contract(a, b, domain_legs(a), [0]), c, domain_legs(a), [0])
        right = contract(a, contract(b, c, domain_legs(b), [0]), domain_legs(a), [0])
        assert is_close(left, right, 1e-11, 1e-11)


def test_a_split_rebuilds_the_tensor():
    '''The two factors of an SVD contract back to the tensor they were split from.'''
    torch.manual_seed(2)
    leg = _leg(su2, [(0,), (2,), (4,)])
    tensor = Tensor.random(su2, [leg, leg], [leg], (0,))
    first, values, second = svd(tensor, absorb = 2)
    rebuilt = contract(first, second, domain_legs(first), [0])
    assert is_close(rebuilt, tensor, 1e-11, 1e-11)
    assert float(values.real.min()) >= 0.0


def test_the_identity_operator_carries_the_norm_of_a_state_with_one_sector_per_bond():
    '''The tree basis normalisation is the physical one at the scale of a state whose bonds carry
    one sector: the identity expectation is the norm of the state.'''
    physical = _leg(su2, [(1,)])
    zero = _leg(su2, [(0,)])
    torch.manual_seed(3)
    sites = [Tensor.random(su2, [zero, physical], [physical], (0,)),
             Tensor.random(su2, [physical, physical], [zero], (0,))]
    state = MPS(sites, physical, center = 0)
    state.normalize()
    assert state.expectation(Hamiltonian(su2, physical, 2).build()) == pytest.approx(1.0, abs = 1e-12)
