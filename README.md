# general_binary

Packed bit strings of two-level sites (spins, orbitals, qubits): one memory layout, one set of operations, and test vectors that fix every result.

- Python: one code path for NumPy and JAX arrays. Functions with static shapes run under `jax.jit`.
- C++20: the header `cpp/include/general_binary/packed.hpp`, with the word count as a template parameter.
- Both reproduce [vectors/cases.txt](vectors/cases.txt). The contract is [docs/spec.md](docs/spec.md).

## Install

```bash
pip install -e ".[jax,dev]"
```

JAX must run in 64-bit mode, `jax.config.update("jax_enable_x64", True)`. Otherwise `uint64` is 32 bits wide, and `pack` raises.

A C++ project links the target `general_binary::general_binary` after `add_subdirectory`.

## Layout

- A row of $N$ sites is $W=\lceil N/64\rceil$ words of `uint64`.
- Site $q$ is bit $q\bmod64$ of word $\lfloor q/64\rfloor$.
- Bits at and above $N$ are zero.
- Rows are ordered by their code $\sum_qb_q2^q$.

## Example

```python
import numpy as np
import general_binary as gb

rows    = gb.pack(np.array([[1, 0, 1], [0, 1, 1]], dtype=np.uint8))    # [[5], [6]]
table   = rows[gb.argsort_rows(rows)]
gb.search_rows(table, gb.from_strings(["011"]))                           # [1]
```

## Operations

| Module | Functions |
| --- | --- |
| `words` | `popcount`, `parity`, `low_mask` |
| `packed` | `n_words`, `pack`, `unpack`, `from_strings`, `to_strings`, `from_ints`, `to_ints`, `check_packed`, `weight`, `parity_and`, `argsort_rows`, `searchsorted_rows`, `search_rows`, `distinct_rows` |
| `pauli` | `multiply`, the product of two Pauli strings with its phase |

`check_packed` and `distinct_rows` read values, so they run on the host. All others keep static shapes.

## Tests

```bash
python -m pytest -q
cmake -S . -B build && cmake --build build && ctest --test-dir build      # C++ against the vectors
python -m general_binary.vectors                                          # regenerate the vectors
```
