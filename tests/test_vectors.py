r"""
The library against ``vectors/cases.txt``, for NumPy and for JAX arrays, and the file against its generator.

-----------------------------------------------
Author          : Maks Kliczkowski
File            : tests/test_vectors.py
-----------------------------------------------
"""

from __future__             import annotations

from pathlib                import Path

import numpy                as np
import pytest

import general_binary       as gb
from general_binary.vectors import generate, parse

CASES_FILE                  = Path(__file__).resolve().parents[1] / "vectors" / "cases.txt"


def _namespace(backend: str):
    if backend == "numpy":
        return np
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax.numpy


def _row(tokens: list[str], xp):
    return xp.asarray(np.array([int(token, 16) for token in tokens], dtype=np.uint64))


def _check(case: list[list[str]], xp) -> bool:
    """True when the library reproduces ``case``."""
    op = case[0][0]
    if op == "popcount":
        return int(gb.popcount(_row(case[1], xp))[0]) == int(case[2][0])
    if op == "parity":
        return int(gb.parity(_row(case[1], xp))[0]) == int(case[2][0])
    if op == "low_mask":
        return int(gb.low_mask(int(case[1][0]))) == int(case[2][0], 16)
    n_sites = int(case[1][0])
    if op == "pack":
        bits    = xp.asarray(np.array([int(bit) for bit in case[2][0]], dtype=np.uint8))
        row     = _row(case[3], xp)
        code    = sum(int(token, 16) << (64 * word) for word, token in enumerate(case[3]))
        packed  = bool(np.array_equal(gb.pack(bits), row)) and bool(np.array_equal(gb.unpack(row, n_sites), bits))
        # Codes of one word are NumPy or JAX arrays; longer codes are Python integers on the host.
        ints    = xp.asarray(np.uint64(code)) if len(case[3]) == 1 else code
        coded   = bool(np.array_equal(gb.from_ints(ints, n_sites), row)) and int(gb.to_ints(row)) == code
        strings = np.array_equal(gb.from_strings(case[2][0]), np.asarray(row)) and gb.to_strings(row, n_sites) == case[2][0]
        return packed and coded and strings
    if op == "parity_and":
        return int(gb.parity_and(_row(case[2], xp), _row(case[3], xp))) == int(case[4][0])
    if op == "less":
        # A stable sort of (b, a) puts a first exactly when c(a) < c(b).
        order = gb.argsort_rows(xp.stack((_row(case[3], xp), _row(case[2], xp))))
        return int(order[0] == 1) == int(case[4][0])
    if op in ("search", "searchsorted"):
        count   = int(case[2][0])
        table   = _row(case[3], xp).reshape(count, gb.n_words(n_sites))
        search  = gb.search_rows if op == "search" else gb.searchsorted_rows
        return int(search(table, _row(case[4], xp)[None])[0]) == int(case[5][0])
    if op == "multiply":
        x1, z1, x2, z2, x3, z3 = (_row(field, xp) for field in case[2:8])
        x, z, power = gb.multiply(x1, z1, x2, z2)
        return bool(np.array_equal(x, x3)) and bool(np.array_equal(z, z3)) and int(power) == int(case[8][0])
    if op == "check":
        try:
            gb.check_packed(_row(case[2], xp), n_sites)
        except (TypeError, ValueError):
            return case[3][0] == "bad"
        return case[3][0] == "ok"
    raise ValueError(f"unknown operation {op!r}")


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_every_vector_case(backend):
    """Every case of vectors/cases.txt, reference values from Python integers; the failed cases are listed together."""
    xp      = _namespace(backend)
    cases   = parse(CASES_FILE.read_text())
    failed  = [" | ".join(" ".join(field) for field in case) for case in cases if not _check(case, xp)]
    assert not failed, f"{len(failed)} of {len(cases)} cases fail:\n" + "\n".join(failed)


def test_file_is_what_the_generator_writes():
    """vectors/cases.txt equals a fresh generation, so the file cannot drift from its generator."""
    assert CASES_FILE.read_text() == generate()


# -----------------------------------------------
#! EOF
# -----------------------------------------------
