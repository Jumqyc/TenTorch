# Tests

```shell
.venv/bin/python -m pytest tests -q                    # 76 passed, 1 skipped, 4 xfailed; about five seconds
TENTORCH_SLOW=1 .venv/bin/python -m pytest tests -q    # adds the long chain, about 75 s
```

`conftest.py` seeds the global torch generator before every test, so a random state is reproducible.
`exact.py` holds the dense diagonalisation the sweeps are checked against, which is a test helper
and not part of the package.

## What is covered

`test_dmrg.py` — the sweep, and the numbers it produces.

- the energy reaches exact diagonalisation for $L = 4, 6, 8$, with no symmetry and with $U(1)$;
- a run leaves a normalised state, and writes the state and the energy onto the model;
- `DMRG.energy()` agrees with `MPS.expectation` on the converged state;
- a larger bond reaches a lower energy, and a bond of two throws weight away where the full bond
  throws none;
- the bond never exceeds the cap it was given;
- `energy()` without a sweep and `run()` without a sweep raise instead of returning nonsense.

With `TENTORCH_SLOW=1`, one system test checks the bulk energy density of the spin-$\tfrac12$
Heisenberg chain, $\epsilon_0 = \tfrac14 - \ln 2 = -0.4431471805599453$, on $L = 64$ with a bond of
64 multiplets to within $5 \times 10^{-3}$. The finite chain is open, so its energy density sits
above the bulk value.

`test_mps.py` — the mixed canonical form and the expectation value.

- the norm is the same wherever the centre sits, for no symmetry and for $U(1)$;
- the expectation value of the Heisenberg operator is the same wherever the centre sits;
- a product state has the energy its spins give, one $-\tfrac14$ per aligned pair.

`test_models.py` — a window operator turned into an `MPO`, and the energies it must reproduce for the
Heisenberg, the AKLT and the ULS chain against exact diagonalisation.

`test_chain.py` — the chain operator of a window: the identity summed over the bonds is the number of
bonds, for $U(1)$ and for $SU(2)$.

`test_layout.py` — the one relabelling a tensor offers: a reading and its inverse are the same
tensor, the norm is the same in every reading, a bend agrees with a cut turn, and the two readings of
a window fold into an operator without losing anything.

`test_reading.py` — readings written through `einsum`: the equation may place the output legs in any
order, two readings compose to the reading their composition names, and the norm does not move.

`test_fold.py` — a reading along a bond that carries a charge, on trivial and on charged bonds: the
entries travel with the leg.

`test_su2.py` — the non-abelian groups at the tensor level, where no dense readout is needed:

- every copy of a vertex has squared norm $d_c$ and the copies of one triple are orthogonal;
- contracting three tensors left first or right first gives the same product, on $SU(2)$ and on
  $SU(3)$ whose fusion carries multiplicities;
- the two factors of an SVD contract back to the tensor;
- the identity operator carries the norm of a state whose bonds each carry one sector.

## What is not covered

- **The engine itself.** The `Tensor`, `layout`, `einsum`, `svd` and `qr` primitives are exercised
  through these tests, but a bug inside a recoupling that still returns a consistent tensor would not
  be caught here. The C++ benches under `bench/` are the only direct measurement.
- **Non-abelian operators.** There is no $SU(2)$ or $SU(3)$ `MPO` yet, so the end-to-end sweep
  cannot be tested for them; the non-abelian groups are exercised at the tensor level only.
- **The transfer of a multi-sector bond.** A state whose bond carries several sectors does not yet
  give its physical norm through the identity operator (the `xfail`s of `test_chain.py` and of the
  group-level identity test): the closed loop of a bond multiplies the reduced sum by the dimension
  of its root, and the MPS layer does not divide that out.
- **The GPU path.** Every test runs on whatever `TENTORCH_DEVICE` names, which defaults to CUDA when
  torch sees a device; nothing asserts that the two devices agree.
- **Truncation edge cases.** An SVD that drops a whole charge sector, a bond that hits the cap
  exactly, or a state whose total charge admits no bond at all are not tested.
