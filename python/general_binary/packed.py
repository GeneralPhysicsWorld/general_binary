r"""
Packed rows: configurations of $N$ two-level sites stored in $W=\lceil N/64\rceil$ words of ``uint64``.

Site $q$ is bit $q\bmod64$ of word $\lfloor q/64\rfloor$, and the bits at and above $N$ are zero (``docs/spec.md``). Rows are ordered by
their code $c(b)=\sum_qb_q2^q$, so word $W-1$ is compared first. ``pack``, ``unpack``, ``weight``, ``parity_and``, ``argsort_rows``,
``searchsorted_rows`` and ``search_rows`` take NumPy or JAX arrays and keep static shapes, so they run under ``jax.jit``. ``check_packed``
and ``distinct_rows`` read the values and run on the host. ``from_ints`` and ``to_ints`` convert codes, and ``from_strings`` and
``to_strings`` convert bit strings. Codes of one word run under ``jax.jit``. Longer codes and bit strings run on the host.

-----------------------------------------------
Author          : Maks Kliczkowski
File            : general_binary/packed.py
-----------------------------------------------
"""

from __future__     import annotations

import numpy        as np

from .words         import WORD_BITS, array_namespace, low_mask, popcount


def n_words(n_sites: int) -> int:
    r"""Words per row of ``n_sites`` sites, $W=\lceil N/64\rceil$."""
    if n_sites < 1:
        raise ValueError(f"n_sites must be positive, got {n_sites}")
    return -(-n_sites // WORD_BITS)


def pack(bits):
    """
    Rows of the bit strings ``bits``.

    Parameters
    ----------
    bits : array of shape (..., N)
        Values 0 and 1, site 0 first. A NumPy input is checked. A JAX input is not, since its values are unknown under ``jax.jit``.

    Returns
    -------
    array of uint64, shape (..., W)
    """
    xp          = array_namespace(bits)
    bits        = xp.asarray(bits)
    if xp is np and not np.all((bits == 0) | (bits == 1)):
        raise ValueError("bits must be 0 or 1")
    n_sites     = bits.shape[-1]
    words       = n_words(n_sites)
    padding     = words * WORD_BITS - n_sites
    if padding:
        bits    = xp.concatenate((bits, xp.zeros((*bits.shape[:-1], padding), dtype=bits.dtype)), axis=-1)
    # The bits of one word are disjoint, so their weighted sum equals their bitwise OR.
    powers      = xp.left_shift(xp.ones(WORD_BITS, dtype=xp.uint64), xp.arange(WORD_BITS, dtype=xp.uint64))
    rows        = xp.sum(bits.reshape(*bits.shape[:-1], words, WORD_BITS).astype(xp.uint64) * powers, axis=-1, dtype=xp.uint64)
    if rows.dtype != np.uint64:
        raise TypeError(f"rows came out as {rows.dtype}, not uint64: enable jax_enable_x64 before packing JAX arrays")
    return rows


def unpack(rows, n_sites: int):
    """
    Bit strings of rows, the inverse of ``pack``.

    Parameters
    ----------
    rows : array of uint64, shape (..., W)
    n_sites : int
        $N$, with $W=\\lceil N/64\\rceil$.

    Returns
    -------
    array of uint8, shape (..., N)
    """
    xp          = array_namespace(rows)
    words       = rows.shape[-1]
    if words != n_words(n_sites):
        raise ValueError(f"rows have {words} words, {n_sites} sites need {n_words(n_sites)}")
    shifts      = xp.arange(WORD_BITS, dtype=xp.uint64)
    bits        = (rows[..., :, None] >> shifts) & xp.uint64(1)
    return bits.reshape(*rows.shape[:-1], words * WORD_BITS)[..., :n_sites].astype(xp.uint8)


def from_ints(codes, n_sites: int):
    r"""
    Rows of the codes $c(b)=\sum_qb_q2^q$.

    For $N\le64$ the codes are integers of any shape, NumPy or JAX, and the rows are the same words with a last axis of length 1, so no
    value is copied for ``uint64`` input. For $N>64$ the codes are Python integers, one or a nested sequence, converted on the host. A
    NumPy or Python input is checked with ``check_packed``. A JAX input is not.

    Returns
    -------
    array of uint64, shape (..., W)
    """
    words = n_words(n_sites)
    if words == 1:
        xp      = array_namespace(codes)
        rows    = xp.asarray(codes, dtype=xp.uint64)[..., None]
    else:
        codes   = np.asarray(codes, dtype=object)
        rows    = np.empty(codes.shape + (words,), dtype=np.uint64)
        for word in range(words):
            rows[..., word] = (codes >> (WORD_BITS * word)) & ((1 << WORD_BITS) - 1)
        xp      = np
    if xp is np:
        check_packed(rows, n_sites)
    return rows


def to_ints(rows):
    """
    Codes of rows (..., W), the inverse of ``from_ints``.

    One word gives an array of ``uint64`` of shape (...), NumPy or JAX. More words give Python integers in a NumPy array of objects,
    computed on the host.
    """
    if rows.shape[-1] == 1:
        return rows[..., 0]
    rows    = np.asarray(rows)
    codes   = np.zeros(rows.shape[:-1], dtype=object)
    for word in range(rows.shape[-1]):
        codes = codes + (rows[..., word].astype(object) << (WORD_BITS * word))
    return codes


def from_strings(strings):
    """
    Rows of bit strings such as ``"0110"``, site 0 first, as ``pack`` reads bits. It runs on the host.

    Parameters
    ----------
    strings : str or nested sequence of str
        Strings of one length $N$, made of ``0`` and ``1``.

    Returns
    -------
    numpy.ndarray of uint64, shape (..., W)
    """
    strings = np.asarray(strings)
    if strings.dtype.kind != "U":
        raise TypeError(f"bit strings must be str, got {strings.dtype}")
    lengths = np.char.str_len(strings)
    n_sites = int(lengths.max(initial=0))
    if n_sites == 0 or np.any(lengths != n_sites):
        raise ValueError("bit strings must be non-empty and of one length")
    # UTF-32 code points of the characters, one per site.
    points  = np.frombuffer(strings.astype(f"<U{n_sites}").tobytes(), dtype=np.uint32).reshape(*strings.shape, n_sites)
    bits    = points.astype(np.int64) - ord("0")
    if np.any((bits != 0) & (bits != 1)):
        raise ValueError("bit strings must contain only 0 and 1")
    return pack(bits.astype(np.uint8))


def to_strings(rows, n_sites: int):
    """Bit strings of rows (..., W), site 0 first: a ``str`` for one row, a NumPy array of ``str`` of shape (...) otherwise. Host side."""
    bits    = np.asarray(unpack(np.asarray(rows), n_sites))
    points  = (bits.astype(np.uint32) + ord("0")).copy(order="C")
    strings = points.view(f"<U{n_sites}").reshape(bits.shape[:-1])
    return str(strings) if strings.ndim == 0 else strings


def check_packed(rows, n_sites: int) -> None:
    """
    Raise unless ``rows`` are packed rows of ``n_sites`` sites: dtype ``uint64``, $W$ words, and no bit set at site $N$ or above.

    It reads the values, so it runs outside ``jax.jit``. A JAX array is copied to the host.
    """
    words       = n_words(n_sites)
    if rows.dtype != np.uint64:
        raise TypeError(f"rows must be uint64, got {rows.dtype}")
    if rows.ndim < 1 or rows.shape[-1] != words:
        raise ValueError(f"rows of {n_sites} sites must have {words} words, got shape {rows.shape}")
    spare       = ~low_mask(n_sites - WORD_BITS * (words - 1))
    if np.any(np.asarray(rows[..., -1]) & spare):
        raise ValueError(f"rows have bits set at or above site {n_sites}")


def weight(rows):
    """Number of set bits of each row of shape (..., W), summed over its words, as ``int64``."""
    xp          = array_namespace(rows)
    return xp.sum(popcount(rows), axis=-1)


def parity_and(rows, masks):
    r"""Parity $|a\wedge m|\bmod2$ of rows $a$ and masks $m$ of shape (..., W), broadcast against each other, as ``int64``."""
    return weight(rows & masks) & 1


def argsort_rows(rows):
    """Stable order of rows of shape (K, W) by their codes, word $W-1$ first."""
    xp          = array_namespace(rows)
    # lexsort takes its last key as the primary key, so the words go in from word 0 to word W-1.
    return xp.lexsort(tuple(rows[:, word] for word in range(rows.shape[-1])))


def _less(a, b):
    """True where the code of row ``a`` is below the code of row ``b``; both of shape (..., W)."""
    xp          = array_namespace(a, b)
    differ      = a != b
    # The most significant differing word decides; argmax over the reversed words finds it.
    top         = a.shape[-1] - 1 - xp.argmax(differ[..., ::-1], axis=-1)
    a_top       = xp.take_along_axis(a, top[..., None], axis=-1)[..., 0]
    b_top       = xp.take_along_axis(b, top[..., None], axis=-1)[..., 0]
    return xp.any(differ, axis=-1) & (a_top < b_top)


def searchsorted_rows(sorted_rows, queries):
    r"""
    First index of rows sorted by their codes whose row is not below each query: where the query would be inserted (NumPy ``searchsorted``,
    side ``left``).

    A binary search with the fixed number of steps $\lfloor\log_2K\rfloor+1$, so the shapes stay static under ``jax.jit``. The cost is
    $O(QW\log K)$ for $Q$ queries.

    Parameters
    ----------
    sorted_rows : array of uint64, shape (K, W)
        Rows in code order (``argsort_rows``).
    queries : array of uint64, shape (..., W)

    Returns
    -------
    array of int64, shape (...), values in [0, K]
    """
    xp          = array_namespace(sorted_rows, queries)
    count       = sorted_rows.shape[0]
    if count == 0:
        return xp.zeros(queries.shape[:-1], dtype=xp.int64)
    flat        = queries.reshape(-1, queries.shape[-1])
    low         = xp.zeros(flat.shape[0], dtype=xp.int64)
    high        = xp.full(flat.shape[0], count, dtype=xp.int64)
    for _ in range(count.bit_length()):
        active  = low < high
        middle  = (low + high) // 2
        below   = _less(sorted_rows[xp.minimum(middle, count - 1)], flat) & active
        low     = xp.where(below, middle + 1, low)
        high    = xp.where(active & ~below, middle, high)
    return low.reshape(queries.shape[:-1])


def search_rows(sorted_rows, queries):
    """
    Index of each query among distinct rows sorted by their codes, or $-1$ where the query is absent; jit-safe (``searchsorted_rows``).

    Parameters
    ----------
    sorted_rows : array of uint64, shape (K, W)
        Distinct rows in code order (``argsort_rows``).
    queries : array of uint64, shape (..., W)

    Returns
    -------
    array of int64, shape (...)
    """
    xp          = array_namespace(sorted_rows, queries)
    count       = sorted_rows.shape[0]
    if count == 0:
        return xp.full(queries.shape[:-1], -1, dtype=xp.int64)
    position    = searchsorted_rows(sorted_rows, queries)
    found       = (position < count) & xp.all(sorted_rows[xp.minimum(position, count - 1)] == queries, axis=-1)
    return xp.where(found, position, -1)


def distinct_rows(rows):
    """
    Distinct rows in code order, the index of every input row among them, and how often each occurs.

    Host side: the number of distinct rows depends on the values. A JAX array is copied to the host.

    Parameters
    ----------
    rows : array of uint64, shape (K, W)

    Returns
    -------
    distinct : numpy.ndarray of uint64, shape (D, W)
    inverse : numpy.ndarray of int64, shape (K,)
        ``distinct[inverse]`` equals ``rows``.
    counts : numpy.ndarray of int64, shape (D,)
    """
    rows        = np.asarray(rows)
    if rows.ndim != 2:
        raise ValueError(f"rows must have shape (K, W), got {rows.shape}")
    if rows.shape[0] == 0:
        return rows.copy(), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    order       = argsort_rows(rows)
    ordered     = rows[order]
    first       = np.ones(len(rows), dtype=bool)
    first[1:]   = np.any(ordered[1:] != ordered[:-1], axis=-1)
    group       = np.cumsum(first) - 1
    inverse     = np.empty(len(rows), dtype=np.int64)
    inverse[order] = group
    return ordered[first], inverse, np.bincount(group).astype(np.int64)


# -----------------------------------------------
#! EOF
# -----------------------------------------------
