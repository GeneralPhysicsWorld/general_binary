r"""
Packed bit strings of two-level sites: one layout and one set of operations (``docs/spec.md``).

A row of $N$ sites is $W=\lceil N/64\rceil$ words of ``uint64``, site $q$ in bit $q\bmod64$ of word $\lfloor q/64\rfloor$. The functions
take NumPy or JAX arrays; JAX must run in 64-bit mode.

-----------------------------------------------
Author          : Maks Kliczkowski
File            : general_binary/__init__.py
-----------------------------------------------
"""

from .packed        import (argsort_rows, check_packed, distinct_rows, from_ints, from_strings, n_words, pack, parity_and, search_rows,
                            searchsorted_rows, to_ints, to_strings, unpack, weight)
from .pauli         import multiply
from .words         import WORD_BITS, array_namespace, low_mask, parity, popcount

__all__ = [
    "WORD_BITS",
    "argsort_rows",
    "array_namespace",
    "check_packed",
    "distinct_rows",
    "from_ints",
    "from_strings",
    "low_mask",
    "multiply",
    "n_words",
    "pack",
    "parity",
    "parity_and",
    "popcount",
    "search_rows",
    "searchsorted_rows",
    "to_ints",
    "to_strings",
    "unpack",
    "weight",
]

# -----------------------------------------------
#! EOF
# -----------------------------------------------
