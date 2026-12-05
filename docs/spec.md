# Specification

This document fixes one bit layout and one meaning for every operation, so that every implementation gives the same result. The file `vectors/cases.txt` is its executable form. An implementation conforms when it reproduces every case of that file.

## Rows

A configuration of $N\ge1$ two-level sites is a bit string $b_0b_1\dots b_{N-1}$ with $b_q\in\{0,1\}$. What a bit means (spin up, occupied orbital, qubit state) belongs to the caller.

- A row stores the configuration in $W=\lceil N/64\rceil$ unsigned 64-bit words.
- Site $q$ is bit $q\bmod 64$ of word $\lfloor q/64\rfloor$. Bit 0 is the least significant bit of word 0.
- The bits at positions $N$ and above in the last word are zero. Every operation keeps this, and `check_packed` rejects a row that breaks it.
- The code of a row is $c(b)=\sum_q b_q2^q$. Rows are ordered by their codes: word $W-1$ is compared first, word 0 last.

Example. For $N=3$ and $b=(1,0,1)$ the row is one word with value $5$.

## Words

- `popcount(w)`: the number of set bits of $w$; `popcount(0) = 0`.
- `parity(w)`: `popcount(w)` modulo 2.
- `low_mask(n)`, $0\le n\le64$: the word with the lowest $n$ bits set; `low_mask(0) = 0` and `low_mask(64)` $=2^{64}-1$.

## Row operations

- `pack`: bits $b$ (values 0 and 1, site 0 first) to the row. `unpack`: the inverse.
- `from_strings`: a bit string such as `0110`, site 0 first, to the row. `to_strings`: the inverse. The string is the reverse of the binary numeral of the code.
- `from_ints`: the code $c(b)$ to the row. `to_ints`: the inverse. For $N\le64$ a code is one unsigned 64-bit word. For $N>64$ it is an integer of arbitrary size.
- `check_packed(row, N)`: raises when the row does not have $W$ words of type `uint64`, or when a bit at position $N$ or above is set.
- `parity_and(a, m)`: $|a\wedge m|\bmod2$, where $|\cdot|$ counts the set bits of all words of a row.
- `argsort_rows`: the stable order of rows by their codes.
- `searchsorted_rows(sorted, q)`: the first index of rows sorted by their codes whose row is not below $q$, in $[0,K]$ (the insertion point).
- `search_rows(sorted, q)`: the index of row $q$ among distinct rows sorted by their codes, or $-1$ when $q$ is absent.
- `distinct_rows`: the distinct rows in code order, the index of each input row among them, and the count of each.

## Pauli strings

A Pauli string on $N$ sites is a pair of rows $(x,z)$. Site $q$ carries $I$, $X$, $Z$ or $Y$ for $(x_q,z_q)=(0,0)$, $(1,0)$, $(0,1)$, $(1,1)$. The string acts on a basis state as

$$
P(x,z)\,|b\rangle=i^{|x\wedge z|}\,(-1)^{|z\wedge b|}\,|b\oplus x\rangle\;,
$$

which is $P(x,z)=i^{|x\wedge z|}X^xZ^z$ with $Z|0\rangle=|0\rangle$ and $Z|1\rangle=-|1\rangle$. This is the standard Pauli string: on one site $(1,1)$ gives $Y|0\rangle=i|1\rangle$ and $Y|1\rangle=-i|0\rangle$. The matrix element $\langle b\oplus x|P(x,z)|b\rangle$ carries the sign of the ket $b$.

The product of two strings is

$$
P(x_1,z_1)\,P(x_2,z_2)=i^{k}\,P(x_1\oplus x_2,\,z_1\oplus z_2)\;,\qquad k=|x_1\wedge z_1|+|x_2\wedge z_2|-|x_3\wedge z_3|+2|z_1\wedge x_2|\bmod 4\;,
$$

with $x_3=x_1\oplus x_2$ and $z_3=z_1\oplus z_2$. It follows from $Z^{z_1}X^{x_2}=(-1)^{|z_1\wedge x_2|}X^{x_2}Z^{z_1}$. `multiply` returns $(x_3,z_3,k)$.

## Test vectors

Grammar of `vectors/cases.txt`:

- A line that starts with `#` is a comment. Blank lines are ignored.
- A case is one line of fields separated by `|`. The first field is the operation.
- A word is 16 lowercase hexadecimal digits. A row is its $W$ words separated by spaces, word 0 first. Integers are decimal. Bits are one string of `0` and `1`, site 0 first.

| Operation | Fields after the operation |
| --- | --- |
| `popcount` | word, count |
| `parity` | word, 0 or 1 |
| `low_mask` | $n$, word |
| `pack` | $N$, bits, row (the same line checks `unpack`, `from_strings`, `to_strings`, `from_ints` and `to_ints`) |
| `parity_and` | $N$, row $a$, row $m$, 0 or 1 |
| `less` | $N$, row $a$, row $b$, 1 when $c(a)<c(b)$ and 0 otherwise |
| `search` | $N$, $K$, the $K$ sorted rows ($KW$ words), row $q$, index or $-1$ |
| `searchsorted` | $N$, $K$, the $K$ sorted rows ($KW$ words), row $q$, insertion index in $[0,K]$ |
| `multiply` | $N$, $x_1$, $z_1$, $x_2$, $z_2$, $x_3$, $z_3$, $k$ |
| `check` | $N$, row (any number of words), `ok` or `bad` |

`python -m general_binary.vectors` writes the file. It computes every expected value with Python integers: a row is its code, and a Pauli product is formed site by site from the single-site table. It never calls the library, so the vectors check the library independently.
