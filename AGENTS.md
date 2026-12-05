# AGENTS.md

`general_binary`: packed bit strings of two-level sites, one layout and one set of operations. Python package in `python/general_binary/`.

## Where things are

- `docs/spec.md`: the layout, the meaning of every operation, and the grammar of the test vectors. It is the contract for every language.
- `vectors/cases.txt`: the test vectors, written by `python -m general_binary.vectors` from Python integer arithmetic.
- `python/general_binary/`: `words.py` (single words), `packed.py` (rows of words), `pauli.py` (Pauli strings as row pairs), `vectors.py` (generator and parser).
- `tests/`: `test_vectors.py` runs every case for NumPy and JAX; `test_packed.py` checks distinct rows and the jitted search on random data.
- `cpp/include/general_binary/packed.hpp`: the C++20 header (`Row<W>`, word and row operations, Pauli product); `cpp/tests/vectors.cpp` runs every case against it.

## Commands

- Tests: `python -m pytest -q`; C++: `cmake -S . -B build && cmake --build build && ctest --test-dir build`.
- Vectors: `python -m general_binary.vectors`, then run the tests.

## Rules

- A change of behavior changes `docs/spec.md`, the generator and the vectors in the same commit.
- The generator computes expected values with Python integers only. It never calls the library.
- One Python implementation serves NumPy and JAX arrays (`words.array_namespace`). Functions that need concrete values (`check_packed`, `distinct_rows`) run on the host and say so.
- No silent truncation: `pack` raises when JAX is not in 64-bit mode, and `check_packed` raises on bits above the last site.
