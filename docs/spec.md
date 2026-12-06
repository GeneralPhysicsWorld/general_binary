# Specification

One bit layout and one meaning for every operation, for every implementation. `vectors/cases.txt` is the executable form: an implementation conforms when it reproduces every case.

## Rows

A configuration of $N\ge1$ sites is $b_0b_1\dots b_{N-1}$, $b_q\in\{0,1\}$. What a bit means (spin up, occupied orbital, qubit state) is up to the caller.

- A row is $W=\lceil N/64\rceil$ unsigned 64-bit words.
- Site $q$ is bit $q\bmod 64$ of word $\lfloor q/64\rfloor$. Bit 0 is the lowest bit of word 0.
- Bits at $N$ and above are zero. Every operation keeps this, and `check_packed` rejects a row that breaks it.
- The code is $c(b)=\sum_q b_q2^q$. Rows are ordered by code, so word $W-1$ is compared first.

Example: $N=3$, $b=(1,0,1)$ is one word of value 5.

## Words

| Function | Result |
| --- | --- |
| `popcount(w)` | number of set bits; `popcount(0) = 0` |
| `parity(w)` | `popcount(w)` mod 2 |
| `low_mask(n)`, $0\le n\le64$ | the lowest $n$ bits set; `low_mask(0) = 0`, `low_mask(64)` $=2^{64}-1$ |

## Row operations

$|\cdot|$ counts the set bits of all words of a row.

| Function | Result |
| --- | --- |
| `pack`, `unpack` | bits (0 or 1, site 0 first) to the row, and back |
| `from_strings`, `to_strings` | a string such as `0110`, site 0 first, to the row, and back; the reverse of the binary numeral |
| `from_ints`, `to_ints` | the code to the row, and back; one `uint64` for $N\le64$, an arbitrary-size integer above |
| `check_packed(row, N)` | raises unless the row has $W$ words of `uint64` and no bit at $N$ or above |
| `parity_and(a, m)` | $\lvert a\wedge m\rvert\bmod2$ |
| `argsort_rows` | the stable order by code |
| `searchsorted_rows(sorted, q)` | the insertion point: the first index whose row is not below $q$, in $[0,K]$ |
| `search_rows(sorted, q)` | the index of $q$ among distinct sorted rows, or $-1$ |
| `distinct_rows` | the distinct rows in code order, the index of each input among them, and the count of each |

## Pauli strings

A Pauli string on $N$ sites is a pair of rows $(x,z)$. Site $q$ carries:

| $(x_q,z_q)$ | $(0,0)$ | $(1,0)$ | $(0,1)$ | $(1,1)$ |
| --- | --- | --- | --- | --- |
| operator | $I$ | $X$ | $Z$ | $Y$ |

It acts as

$$
P(x,z)\,|b\rangle=i^{|x\wedge z|}\,(-1)^{|z\wedge b|}\,|b\oplus x\rangle ,
$$

so $P(x,z)=i^{|x\wedge z|}X^xZ^z$ with $Z|0\rangle=|0\rangle$. On one site $(1,1)$ gives $Y|0\rangle=i|1\rangle$ and $Y|1\rangle=-i|0\rangle$, the standard $Y$. The sign comes from the ket $b$.

The product is

$$
P(x_1,z_1)\,P(x_2,z_2)=i^{k}\,P(x_3,z_3),\qquad k=|x_1\wedge z_1|+|x_2\wedge z_2|-|x_3\wedge z_3|+2|z_1\wedge x_2|\bmod 4 ,
$$

with $x_3=x_1\oplus x_2$ and $z_3=z_1\oplus z_2$. It follows from $Z^{z_1}X^{x_2}=(-1)^{|z_1\wedge x_2|}X^{x_2}Z^{z_1}$. `multiply` returns $(x_3,z_3,k)$.

## Test vectors

Grammar of `vectors/cases.txt`:

- `#` starts a comment. Blank lines are ignored.
- A case is one line of `|`-separated fields. The first field is the operation.
- A word is 16 lowercase hex digits. A row is its $W$ words, space-separated, word 0 first.
- Integers are decimal. Bits are one string of `0` and `1`, site 0 first.

| Operation | Fields after the operation |
| --- | --- |
| `popcount` | word, count |
| `parity` | word, 0 or 1 |
| `low_mask` | $n$, word |
| `pack` | $N$, bits, row; also checks `unpack`, `from_strings`, `to_strings`, `from_ints`, `to_ints` |
| `parity_and` | $N$, row $a$, row $m$, 0 or 1 |
| `less` | $N$, row $a$, row $b$, 1 when $c(a)<c(b)$, else 0 |
| `search` | $N$, $K$, the $K$ sorted rows ($KW$ words), row $q$, index or $-1$ |
| `searchsorted` | $N$, $K$, the $K$ sorted rows ($KW$ words), row $q$, insertion index in $[0,K]$ |
| `multiply` | $N$, $x_1$, $z_1$, $x_2$, $z_2$, $x_3$, $z_3$, $k$ |
| `check` | $N$, row (any number of words), `ok` or `bad` |

`python -m general_binary.vectors` writes the file with Python integers only: a row is its code, and a Pauli product is built site by site from the one-site table. It never calls the library, so the vectors check the library independently.
