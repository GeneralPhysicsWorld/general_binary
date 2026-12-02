r"""
Distinct rows and the row search on random data across word boundaries, against Python integer codes.

-----------------------------------------------
Author          : Maks Kliczkowski
File            : tests/test_packed.py
-----------------------------------------------
"""

from __future__         import annotations

from collections        import Counter

import numpy            as np
import pytest

import general_binary   as gb

N_SITES                 = 130


def _codes_to_rows(codes: list[int]) -> np.ndarray:
    words = gb.n_words(N_SITES)
    return np.array([[(code >> (64 * word)) & ((1 << 64) - 1) for word in range(words)] for code in codes], dtype=np.uint64)


def _rows_to_codes(rows: np.ndarray) -> list[int]:
    return [sum(int(word) << (64 * index) for index, word in enumerate(row)) for row in rows]


def test_distinct_rows_match_python_codes():
    """Distinct rows come out in code order with their counts, and distinct[inverse] rebuilds the input (reference: Counter of codes)."""
    rng                         = np.random.default_rng(1)
    pool                        = [int(rng.integers(0, 2**63)) << int(rng.integers(0, 67)) for _ in range(60)]
    codes                       = [pool[index] for index in rng.integers(0, len(pool), 500)]
    rows                        = _codes_to_rows(codes)
    distinct, inverse, counts   = gb.distinct_rows(rows)
    reference                   = Counter(codes)
    assert _rows_to_codes(distinct) == sorted(reference)
    assert counts.tolist() == [reference[code] for code in sorted(reference)]
    assert np.array_equal(distinct[inverse], rows)


def test_search_rows_under_jit():
    """The jitted search finds every stored row at its sorted index and returns -1 for absent rows (reference: a Python dict)."""
    jax                         = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    rng                         = np.random.default_rng(2)
    stored                      = sorted({int(rng.integers(0, 2**63)) << int(rng.integers(0, 67)) for _ in range(257)})
    absent                      = [code + 1 for code in stored if code + 1 not in set(stored)][:40]
    queries                     = _codes_to_rows(stored + absent)
    found                       = jax.jit(gb.search_rows)(jax.numpy.asarray(_codes_to_rows(stored)), jax.numpy.asarray(queries))
    index                       = {code: position for position, code in enumerate(stored)}
    assert np.asarray(found).tolist() == [index.get(code, -1) for code in stored + absent]


# -----------------------------------------------
#! EOF
# -----------------------------------------------
