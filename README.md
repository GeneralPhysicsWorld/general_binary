# general_binary

Packed bit strings of two-level sites (spins, occupied orbitals, qubits): one memory layout, one set of operations, and test vectors that fix the expected result of every operation. The layout and the meaning of each operation are in [docs/spec.md](docs/spec.md). Every implementation reproduces [vectors/cases.txt](vectors/cases.txt).

The Python implementation works on NumPy and JAX arrays with the same code. Functions with static shapes run under `jax.jit`. The C++20 header `cpp/include/general_binary/packed.hpp` holds the same layout and operations, with the word count as a template parameter.

## Install

```bash
pip install -e ".[jax,dev]"
```

JAX must run in 64-bit mode (`jax.config.update("jax_enable_x64", True)`; NetKet sets it). Without it `jax.numpy.uint64` is 32 bits wide, and `pack` raises.

## Layout

A row of $N$ sites is $W=\lceil N/64\rceil$ words of `uint64`. Site $q$ is bit $q\bmod64$ of word $\lfloor q/64\rfloor$, and the bits at and above $N$ are zero. Rows are ordered by the integer $\sum_qb_q2^q$.

## Example

```python
import numpy as np
import general_binary as gb

bits    = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.uint8)
rows    = gb.pack(bits)                         # [[5], [6]]
order   = gb.argsort_rows(rows)
table   = rows[order]
gb.search_rows(table, gb.pack(np.array([[0, 1, 1]], dtype=np.uint8)))   # [1]
```

## Operations

| Module | Functions |
| --- | --- |
| `words` | `popcount`, `parity`, `low_mask` |
| `packed` | `pack`, `unpack`, `check_packed`, `weight`, `parity_and`, `argsort_rows`, `searchsorted_rows`, `search_rows`, `distinct_rows` |
| `pauli` | `multiply` (products of Pauli strings with their phase) |

`check_packed` and `distinct_rows` read values and run on the host. The others keep static shapes.

## Tests

```bash
python -m pytest -q
cmake -S . -B build && cmake --build build && ctest --test-dir build     # C++ header against the vectors
```

A C++ project links the INTERFACE target `general_binary::general_binary` after `add_subdirectory`.

`python -m general_binary.vectors` rewrites `vectors/cases.txt` from Python integer arithmetic, independent of the library.
