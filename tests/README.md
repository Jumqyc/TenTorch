# Tests

```shell
.venv/bin/python -m pytest tests -q                    # 10 passed, about a second
```

`conftest.py` seeds the global torch generator before every test, so a random state is reproducible.

## What is covered

`test_flatnets.py` — the operator construction of the per-leg engine.

- the conjugate of a tensor is materialised, not a lazy view the raw kernels would drop;
- the Heisenberg bond operator has the entries of the $S_1 \cdot S_2$ matrix in the spin basis;
- closing the automaton over two sites gives the bond operator, and over three sites the sum of the
  two bonds, with no identity term;
- the operator passes an inner product and an outer product consistently.

`test_flatdmrg.py` — the two site driver on the Heisenberg chain.

- the energy reaches the tree engine's reference values, which agree with exact diagonalisation:
  $L = 2, 4, 6, 8$ at $-0.75$, $-1.6160254038$, $-2.4935771339$, $-3.3749325987$, to $10^{-10}$;
- the energy of the last window is the energy of the state the sweep leaves;
- a smaller bond cannot beat a larger one.
