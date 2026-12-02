r"""
Pauli strings as pairs of packed rows $(x,z)$, and their products.

Site $q$ carries $I$, $X$, $Z$ or $Y$ for $(x_q,z_q)=(0,0)$, $(1,0)$, $(0,1)$, $(1,1)$. The string acts as
$P(x,z)|b\rangle=i^{|x\wedge z|}(-1)^{|z\wedge b|}|b\oplus x\rangle$, the standard Pauli string, with the sign on the ket $b$
(``docs/spec.md``). The functions take NumPy or JAX arrays and run under ``jax.jit``.

-----------------------------------------------
Author          : Maks Kliczkowski
File            : general_binary/pauli.py
-----------------------------------------------
"""

from __future__     import annotations

from .packed        import weight


def multiply(x1, z1, x2, z2):
    r"""
    Products $P(x_1,z_1)P(x_2,z_2)=i^kP(x_3,z_3)$ of Pauli strings, element by element.

    With $P(x,z)=i^{|x\wedge z|}X^xZ^z$ and $Z^{z_1}X^{x_2}=(-1)^{|z_1\wedge x_2|}X^{x_2}Z^{z_1}$ the product is exact:
    $x_3=x_1\oplus x_2$, $z_3=z_1\oplus z_2$ and $k=|x_1\wedge z_1|+|x_2\wedge z_2|-|x_3\wedge z_3|+2|z_1\wedge x_2|\bmod4$.

    Parameters
    ----------
    x1, z1, x2, z2 : arrays of uint64, shape (..., W)
        Broadcast against each other.

    Returns
    -------
    x3, z3 : arrays of uint64, shape (..., W)
    k : array of int64, shape (...)
        The power of $i$, in $\{0,1,2,3\}$.
    """
    x3          = x1 ^ x2
    z3          = z1 ^ z2
    k           = (weight(x1 & z1) + weight(x2 & z2) - weight(x3 & z3) + 2 * weight(z1 & x2)) % 4
    return x3, z3, k


# -----------------------------------------------
#! EOF
# -----------------------------------------------
