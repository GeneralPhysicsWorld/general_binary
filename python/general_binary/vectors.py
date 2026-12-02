r"""
The test vectors of ``vectors/cases.txt``: their generator and their parser.

``python -m general_binary.vectors [path]`` writes the file (default: ``vectors/cases.txt`` of the repository). Every expected value comes
from Python integers: a row is its code $c(b)=\sum_qb_q2^q$, and a Pauli product is formed site by site from the single-site table. The
library is not called here, so the vectors test it independently. The grammar is in ``docs/spec.md``.

-----------------------------------------------
Author          : Maks Kliczkowski
File            : general_binary/vectors.py
-----------------------------------------------
"""

from __future__     import annotations

import bisect
import random
import sys
from pathlib        import Path

# Seed of the random cases: a fixed seed makes the file reproducible, so the tests can compare it with a fresh generation.
SEED                = 20261202
WORD_MASK           = (1 << 64) - 1
# Sizes at and around the word boundaries.
SIZES               = (1, 2, 63, 64, 65, 128, 129)
# Site letter of (x_q, z_q).
LETTERS             = {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}
BITS_OF_LETTER      = {letter: bits for bits, letter in LETTERS.items()}
# Single-site products of standard Pauli matrices: (a, b) -> (letter of a b, power of i).
SITE_PRODUCTS       = {
    ("I", "I")      : ("I", 0),
    ("I", "X")      : ("X", 0),
    ("I", "Y")      : ("Y", 0),
    ("I", "Z")      : ("Z", 0),
    ("X", "I")      : ("X", 0),
    ("X", "X")      : ("I", 0),
    ("X", "Y")      : ("Z", 1),
    ("X", "Z")      : ("Y", 3),
    ("Y", "I")      : ("Y", 0),
    ("Y", "X")      : ("Z", 3),
    ("Y", "Y")      : ("I", 0),
    ("Y", "Z")      : ("X", 1),
    ("Z", "I")      : ("Z", 0),
    ("Z", "X")      : ("Y", 1),
    ("Z", "Y")      : ("X", 3),
    ("Z", "Z")      : ("I", 0),
}


# -----------------------------------------------
# Rows as Python integers
# -----------------------------------------------


def _row(code: int, n_sites: int) -> str:
    """The row of ``code`` as hexadecimal words, word 0 first."""
    words = -(-n_sites // 64)
    return " ".join(f"{(code >> (64 * word)) & WORD_MASK:016x}" for word in range(words))


def _bits(code: int, n_sites: int) -> str:
    """The bits of ``code``, site 0 first."""
    return "".join(str((code >> site) & 1) for site in range(n_sites))


def _pauli_product(x1: int, z1: int, x2: int, z2: int, n_sites: int) -> tuple[int, int, int]:
    """The product of two Pauli strings, site by site from ``SITE_PRODUCTS``: ``(x3, z3, k)``."""
    x3      = 0
    z3      = 0
    power   = 0
    for site in range(n_sites):
        first           = LETTERS[((x1 >> site) & 1, (z1 >> site) & 1)]
        second          = LETTERS[((x2 >> site) & 1, (z2 >> site) & 1)]
        letter, phase   = SITE_PRODUCTS[(first, second)]
        bit_x, bit_z    = BITS_OF_LETTER[letter]
        x3             |= bit_x << site
        z3             |= bit_z << site
        power          += phase
    return x3, z3, power % 4


# -----------------------------------------------
# Cases
# -----------------------------------------------


def _word_cases(rng: random.Random) -> list[str]:
    words   = [0, 1, 1 << 63, WORD_MASK] + [rng.getrandbits(64) for _ in range(6)]
    lines   = [f"popcount | {word:016x} | {word.bit_count()}" for word in words]
    lines  += [f"parity | {word:016x} | {word.bit_count() & 1}" for word in words]
    lines  += [f"low_mask | {n_bits} | {(1 << n_bits) - 1:016x}" for n_bits in (0, 1, 31, 63, 64)]
    return lines


def _pack_cases(rng: random.Random) -> list[str]:
    lines = []
    for n_sites in SIZES:
        for code in (0, (1 << n_sites) - 1, rng.getrandbits(n_sites), rng.getrandbits(n_sites)):
            lines.append(f"pack | {n_sites} | {_bits(code, n_sites)} | {_row(code, n_sites)}")
    return lines


def _parity_and_cases(rng: random.Random) -> list[str]:
    lines = []
    for n_sites in (1, 64, 65, 129):
        pairs = [(rng.getrandbits(n_sites), rng.getrandbits(n_sites)) for _ in range(3)] + [(rng.getrandbits(n_sites), 0)]
        for row, mask in pairs:
            lines.append(f"parity_and | {n_sites} | {_row(row, n_sites)} | {_row(mask, n_sites)} | {(row & mask).bit_count() & 1}")
    return lines


def _less_cases(rng: random.Random) -> list[str]:
    lines = []
    for n_sites in (64, 65, 129):
        same    = rng.getrandbits(n_sites)
        pairs   = [(rng.getrandbits(n_sites), rng.getrandbits(n_sites)) for _ in range(3)] + [(same, same)]
        if n_sites > 64:
            # One pair differs only in word 0, one only in the top word: the top word must decide.
            pairs += [(same & ~1, same | 1), (same | (1 << (n_sites - 1)), same & ~(1 << (n_sites - 1)))]
        for first, second in pairs:
            lines.append(f"less | {n_sites} | {_row(first, n_sites)} | {_row(second, n_sites)} | {int(first < second)}")
    return lines


def _search_cases(rng: random.Random) -> list[str]:
    lines = []
    for n_sites, count in ((5, 0), (5, 1), (5, 7), (64, 7), (70, 33), (129, 7)):
        codes   = sorted(rng.sample(range(1 << n_sites), count)) if n_sites < 16 else sorted({rng.getrandbits(n_sites) for _ in range(count)})
        table   = " ".join(_row(code, n_sites) for code in codes)
        absent  = [code for code in (0, (1 << n_sites) - 1, rng.getrandbits(n_sites)) if code not in codes]
        for query in codes + absent:
            index = codes.index(query) if query in codes else -1
            lines.append(f"search | {n_sites} | {len(codes)} | {table} | {_row(query, n_sites)} | {index}")
            lines.append(f"searchsorted | {n_sites} | {len(codes)} | {table} | {_row(query, n_sites)} | {bisect.bisect_left(codes, query)}")
    return lines


def _multiply_cases(rng: random.Random) -> list[str]:
    # Every pair of single-site letters, then random strings across the word boundaries.
    strings = [(1, x1, z1, x2, z2) for x1 in (0, 1) for z1 in (0, 1) for x2 in (0, 1) for z2 in (0, 1)]
    for n_sites in (2, 3, 65, 129):
        strings += [(n_sites, *(rng.getrandbits(n_sites) for _ in range(4))) for _ in range(4)]
    lines = []
    for n_sites, x1, z1, x2, z2 in strings:
        x3, z3, power = _pauli_product(x1, z1, x2, z2, n_sites)
        rows = " | ".join(_row(value, n_sites) for value in (x1, z1, x2, z2, x3, z3))
        lines.append(f"multiply | {n_sites} | {rows} | {power}")
    return lines


def _check_cases(rng: random.Random) -> list[str]:
    lines = []
    for n_sites in (1, 63, 64, 65, 129):
        lines.append(f"check | {n_sites} | {_row(rng.getrandbits(n_sites), n_sites)} | ok")
        if n_sites % 64:
            # A bit at site N lies in the spare part of the last word.
            lines.append(f"check | {n_sites} | {_row(rng.getrandbits(n_sites) | (1 << n_sites), n_sites)} | bad")
    # Wrong numbers of words.
    lines.append(f"check | 64 | {_row(0, 128)} | bad")
    lines.append(f"check | 65 | {_row(0, 64)} | bad")
    return lines


def generate() -> str:
    """The text of ``vectors/cases.txt``."""
    rng         = random.Random(SEED)
    sections    = [_word_cases, _pack_cases, _parity_and_cases, _less_cases, _search_cases, _multiply_cases, _check_cases]
    lines       = ["# Test vectors of general_binary; grammar and meaning in docs/spec.md.", "# Written by: python -m general_binary.vectors"]
    for section in sections:
        lines += ["", f"# {section.__name__.strip('_').removesuffix('_cases')}"] + section(rng)
    return "\n".join(lines) + "\n"


def parse(text: str) -> list[list[list[str]]]:
    """The cases of ``text``: one list of fields per case, each field a list of tokens. Comments and blank lines are skipped."""
    cases = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            cases.append([field.split() for field in line.split("|")])
    return cases


def main() -> None:
    """Write the vectors to the path given as the first argument, or to ``vectors/cases.txt`` of the repository."""
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "vectors" / "cases.txt"
    path.write_text(generate())


if __name__ == "__main__":
    main()

# -----------------------------------------------
#! EOF
# -----------------------------------------------
