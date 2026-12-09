# TenTorch

A Python library for one-dimensional tensor networks whose tensors are block-sparse under a compact group, built on PyTorch.

- TeNPy is a mature DMRG package on numpy that is easy to use, but it runs on the CPU, and its
symmetry classes cover groups through their Clebsch-Gordan coefficients.
- TensorKit.jl carries the full fusion-category picture, but it is Julia and CPU native.

TenTorch works at the group level: a symmetry states its Clebsch-Gordan tensor and nothing else, and
the tensors store one dense block per assignment of a sector to every leg, so a block is an ordinary
`torch` array that can live on the GPU.

## Status


| layer | state |
| --- | --- |
| symmetry groups | done: no symmetry, $U(1)$, $Z_n$, $SU(2)$, $SU(3)$, fermion parity; a group states its Clebsch-Gordan tensor |
| legs, per-leg blocks | done: one dense block per assignment of a sector to every leg |
| `einsum`, `contract`, `inner`, `norm` | done, with a plan cache per shape |
| `permute`, `layout`, `svd`, `svdvals`, `qr`, `rq` | done; `layout` moves legs between the sides, and the bond of a split carries the charge sectors |
| `MPS`, mixed canonical form | done, `qr`/`rq` moves verified against the norm and the expectation |
| `MPO` | the container is done; the only builder is the Heisenberg chain, abelian groups only |
| `DMRG` | two site, the energies agree with the previous tree engine to $10^{-11}$ at $L = 32$ with bond 64, and a sweep takes 1.2 s there |
| non-abelian `MPO` | **deferred**: the $SU(2)$/$SU(3)$ Heisenberg operator needs a Cartan-weight construction; the engine underneath is abelian-agnostic |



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
symmetry/     the groups, their sectors and the leg: the Python surface of the C++ engine
tensors/      the per-leg block tensor, its contractions and its decompositions
flatnets/     MPS and MPO, the Heisenberg operator, the Krylov solver and the DMRG
_ext/         the C++ engine and the build script
```

- `tentorch/symmetry` — a `Sector` is a tuple of charges; a `Group` gives the fusion outcomes, the
  duality, the quantum dimension and the Clebsch-Gordan tensor.  A `Leg` is a sorted list of sectors,
  each with a multiplicity: the leg of a block basis.
- `tentorch/tensors` — a `Tensor` stores its legs as a flat list, a side flag per leg, the total
  charge, and one dense block per assignment of a sector to every leg.  The charge of a tensor is
  $\sum_{\text{above}} q - \sum_{\text{below}} \bar q$; `contract` and `einsum` pair the legs a
  label joins: two legs on opposite sides of the split pair equal sectors, two on the same side pair
  dual ones.  `permute` reorders the legs and `layout` moves them between the sides, conjuring the
  leg it moves; `svd`/`qr`/`rq` lay the blocks of one bond charge as one matrix and decompose it, so
  both factors are orthonormal along the bond.
- `tentorch/flatnets` — the state in mixed canonical form, the operator container, the Heisenberg
  bond operator and its automaton of four virtual states, the Lanczos iteration on the per-leg
  tensors, and the two site driver.
- `tentorch/_ext` — the C++ engine: the groups (with the $SU(2)$ and $SU(3)$ Clebsch-Gordan
  tensors), the per-leg tensor and its kernels, compiled on first import.

The engine has no fusion tree and no associator: the legs are the basis, a block is a plain dense
matrix over the multiplicities, and the charge sectors enter only through the block keys.  That
choice trades the non-abelian multiplets for abelianising the legs, which keeps the block products
plain matrix products.

## Performance

Measured on this box on one CPU thread (WSL2, `OMP_NUM_THREADS=1`), `u1`, open chain, three Krylov
steps per window; the energies match the previous tree engine to $10^{-11}$:

| chain | bond | this engine, s/sweep | the tree engine, s/sweep | energy |
| --- | --- | --- | --- | --- |
| $L=16$ | 32 | 0.19 | 1.02 | $-6.911737143322$ |
| $L=32$ | 64 | 1.19 | 8.77 | $-13.997315618007$ |

`bench_dmrg.py` prints the numbers of the build it runs against, so re-measure on a quiet box rather
than quoting these.

The GPU has not been measured on this engine: the CUDA build of the extension does not import on
the WSL box these numbers come from (a driver problem, not the engine), so every run here is on the
CPU.  `TENTORCH_DEVICE=cpu` forces the CPU.

## Tests

```shell
.venv/bin/python -m pytest tests -q                    # 10 tests, about a second
```

`tests/README.md` says what is covered and what is not.

## Documentation

`doc/main.pdf` (built from `doc/main.tex` with `pdflatex`) is the theory: the group picture, the
Clebsch-Gordan data, the charge flow and the diagram algorithm.  It still describes the fusion-tree
reading the engine used before the per-leg rewrite; the code's reading is the one above, and the
notes need the rewrite.

The notebooks under `examples/` were written against an earlier API and are kept for their pictures,
not as examples.
