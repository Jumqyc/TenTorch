# bench

| File | What it is |
| --- | --- |
| `bench_dmrg.py` | The driver end to end: a two site DMRG run on the Heisenberg chain, one line per sweep. |

## Running

```bash
.venv/bin/python -u bench/bench_dmrg.py 16 32 3              # L=16, bond 32, 3 sweeps
TENTORCH_DEVICE=cpu .venv/bin/python -u bench/bench_dmrg.py 32 64 3 --cat nosym
```

## Numbers

Measured on this box (WSL, RTX 4060 present but unused here, single threaded BLAS), per sweep of
two passes over the chain:

| size | bond | sweep | energy |
| --- | --- | --- | --- |
| L=16 | 32 | 0.19 s | -6.911737143322 |
| L=32 | 64 | 1.19 s | -13.997315618007 |

Run to run the same case moves by about ±10 per cent, so compare implementations inside one run,
never across runs.
