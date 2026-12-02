r"""
Operations on single 64-bit words: the population count, the parity and the low mask.

The functions take NumPy or JAX arrays of ``uint64`` words and return an array of the same library (``array_namespace``). JAX must run in
64-bit mode (``jax_enable_x64``): without it, ``jax.numpy.uint64`` is 32 bits wide. ``packed.pack`` raises in that case.

-----------------------------------------------
Author          : Maks Kliczkowski
File            : general_binary/words.py
-----------------------------------------------
"""

from __future__     import annotations

import numpy        as np

# Bits per word of a packed row (docs/spec.md).
WORD_BITS           = 64


def array_namespace(*arrays):
    """The array library of the inputs: ``jax.numpy`` when any input is a JAX array or tracer, NumPy otherwise."""
    for array in arrays:
        if type(array).__module__.split(".")[0] in ("jax", "jaxlib"):
            import jax.numpy as jnp
            return jnp
    return np


def popcount(words):
    """Number of set bits of each word, as ``int64``."""
    xp = array_namespace(words)
    return xp.bitwise_count(words).astype(xp.int64)


def parity(words):
    """Number of set bits of each word modulo 2, as ``int64``."""
    return popcount(words) & 1


def low_mask(n_bits: int) -> np.uint64:
    """The word with the lowest ``n_bits`` bits set, for ``0 <= n_bits <= 64``. ``low_mask(64)`` has all 64 bits set."""
    if not 0 <= n_bits <= WORD_BITS:
        raise ValueError(f"n_bits must lie in [0, {WORD_BITS}], got {n_bits}")
    # Python integers have no width, so 2^64 - 1 is formed exactly before the conversion.
    return np.uint64((1 << n_bits) - 1)


# -----------------------------------------------
#! EOF
# -----------------------------------------------
