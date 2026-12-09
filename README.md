# TenTorch

A Python library for one-dimensional tensor networks whose tensors are block-sparse under a compact group, built on PyTorch.

- TeNPy is a mature DMRG package on numpy that is easy to use, but it runs on the CPU, and its
symmetry classes cover groups through their Clebsch-Gordan coefficients.
- TensorKit.jl carries the full fusion-category picture, but it is Julia and CPU native.

TenTorch works at the group level: a symmetry states its Clebsch-Gordan tensor and nothing else, the
associator is derived from it, and the block-sparse tensors, the splittings and the contractions run on
ordinary `torch` arrays so a block can live on the GPU.

## Status


| layer | state |
| --- | --- |
| symmetry groups | done: no symmetry, $U(1)$, $Z_n$, $SU(2)$, $SU(3)$, fermion parity; a group states its Clebsch-Gordan tensor and the associator is derived from it |
| legs, fusion trees, blocks | done |
| `einsum`, `contract`, `inner`, `norm` | done, with a plan cache per shape |
| `layout`, `svd`, `svdvals`, `qr`, `rq` | done; `layout` re-expresses a tensor in any reading, and the bond of a split carries the charge sectors |
| `MPS`, mixed canonical form | done, `qr`/`rq` moves verified against the norm and the expectation |
| `MPO` | the container is done; the only builder is the Heisenberg chain, abelian groups only |
| `DMRG` | two site, verified against exact diagonalisation for $L = 4, 6, 8$ |
| non-abelian `MPO` | **not implemented**: `heisenberg()` raises for $SU(2)$ and $SU(3)$, because a coefficient in the coupled tree basis is not a plain matrix element |



## Install

Requires Python 3.12 or newer and PyTorch. From the repository root:

```shell
python -m pip install -e .
```

The packages also live at the repository root, so running Python from the root works without
installing anything.

The engine is a C++ extension. It compiles itself on first import, or ahead of time with

```shell
.venv/bin/python tentorch/_ext/build.py --jobs 1
```

One compile job needs about 2.5 GiB of host memory and the build refuses to start below that rather
than swap the machine to death; `--jobs` above one multiplies the requirement.

## The layers

```
symmetry/     the groups, the legs and the fusion trees (C++ engine, Python surface)
tensors/      the block-sparse tensor, its block layout, and the einsum
linalg/       svd, svdvals, qr, rq and the Krylov eigensolver
networks/     MPS and MPO
models/       Model, and the Heisenberg window operator that builds its MPO
algorithms/   DMRG, dmrg, and exact diagonalisation
```

- `tentorch/symmetry` — a `Sector` is a tuple of charges; a `Group` gives the fusion outcomes, the
  duality, the quantum dimension and the Clebsch-Gordan tensor of one vertex. Adding a symmetry means
  adding one subclass in `tentorch/symmetry/cat`.
- `tentorch/tensors` — a `Tensor` carries a codomain and a domain of `Leg`s and one block per pair of
  fusion trees; `layout` re-expresses a tensor in any other reading, one associator per exchange, and
  `einsum` plans the shape of an equation once and caches the plan.
- `tentorch/linalg` — the splittings, and `lanczos` for the ground state of one window.
- `tentorch/networks/mps.py`, `mpo.py` — the state in mixed canonical form, and an operator whose
  sites carry `(bond left, out)` on the codomain and `(in, bond right)` on the domain.
- `tentorch/models` — `Model` (the physics, and the slots a driver writes back into) and the
  Heisenberg window operator that `Hamiltonian` turns into an `MPO`.
- `tentorch/algorithms` — the two site sweep and the reference diagonalisation.

## Performance

Measured on this box on one CPU thread (WSL2, `OMP_NUM_THREADS=1`), `u1`, `n_iter = 5`, open chain;
the energy of every run matches the dense value to $10^{-11}$:

| chain | bond | CPU s/sweep, in order |
| --- | --- | --- |
| $L=16$ | 32 | 0.39 / 0.50 / 0.42 / 0.33 |
| $L=32$ | 64 | 1.60 / 3.35 / 4.86 |

The later sweeps are the ones to compare: the bond still grows during the first two, so the steady
state of the first chain is the last row.  `bench_dmrg.py` prints the numbers of the build it runs
against, so re-measure on a quiet box rather than quoting these.

The engine keeps the non-abelian multiplets: a block is a matrix over fusion trees, so moving the
cut costs one associator per exchanged pair, and a contraction aggregates the trees into one block
product.  A code with abelianised legs has bigger dense blocks and no recoupling, so its numbers on
the same chains are not directly comparable.  A one-shot contraction of all operands was implemented
and measured against the tree contraction; it was faster only while the bond carried a few
multiplets and was several times slower from the second sweep on, and the finding is recorded in
`tentorch/tensors/TODOs.txt` (item 4).

The GPU has not been measured on this engine: the CUDA build of the extension does not import on
the WSL box these numbers come from (a driver problem, not the engine), so every run here is on the
CPU.  `TENTORCH_DEVICE=cpu` forces the CPU.

`bench/` holds the measurement scripts: `bench_dmrg.py` for the sweep above and `build.py` for the
C++ engine benchmarks. `bench/README.md` records what each one measures.

## Tests

```shell
.venv/bin/python -m pytest tests -q                    # 76 tests, about five seconds
TENTORCH_SLOW=1 .venv/bin/python -m pytest tests -q    # adds the long chain, about 75 s
```

`tests/README.md` says what is covered and what is not.

## Documentation

`doc/main.pdf` (built from `doc/main.tex` with `pdflatex`) is the theory: the group picture, how it
becomes a category, a worked $SU(2)$ fusion example, the diagram algorithm, and charge flow.  The
notes still develop the fusion-category picture; the code now builds everything from the group's
Clebsch-Gordan tensor, so the notes are ahead of it and a rewrite is pending.

The notebooks under `examples/` were written against an earlier API — `tentorch.dmrg(model)`, a
`tentorch.sites` module, an Ising and an AKLT model — and do not run against the current package.
They are kept for the pictures, not as examples.

## License

MIT, copyright (c) 2026 Yuchen Qian.
