/**
 * @file packed.hpp
 * @brief Packed rows of two-level sites in C++: the layout and the operations of docs/spec.md.
 *
 * A row of N sites is W = ceil(N / 64) words of uint64. Site q is bit q mod 64 of word floor(q / 64), and the bits at and above N are
 * zero. Rows are ordered by their code sum_q b_q 2^q, so word W - 1 is compared first. The word count W is a template parameter, so a
 * row is a value type of fixed size with no heap allocation. Every function reproduces vectors/cases.txt.
 *
 * -----------------------------------------------
 * Author          : Maks Kliczkowski
 * File            : general_binary/packed.hpp
 * -----------------------------------------------
 */

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

namespace general_binary {

/// Bits per word of a row.
inline constexpr std::size_t word_bits = 64;

/// Words per row of n_sites sites, W = ceil(N / 64).
constexpr std::size_t n_words(std::size_t n_sites) {
    if (n_sites < 1) {
        throw std::invalid_argument("n_sites must be positive");
    }
    return (n_sites + word_bits - 1) / word_bits;
}

/// Number of set bits of a word.
constexpr int popcount(std::uint64_t word) {
    return std::popcount(word);
}

/// Number of set bits of a word modulo 2.
constexpr int parity(std::uint64_t word) {
    return std::popcount(word) & 1;
}

/// The word with the lowest n bits set, 0 <= n <= 64.
constexpr std::uint64_t low_mask(std::size_t n) {
    if (n > word_bits) {
        throw std::invalid_argument("low_mask needs n <= 64");
    }
    return n == word_bits ? ~std::uint64_t{0} : (std::uint64_t{1} << n) - 1;
}

/**
 * @brief A packed row of W words, word 0 first.
 *
 * A standard-layout aggregate of W uint64, so a contiguous array of K rows has the memory of a (K, W) array of uint64 in row-major order.
 */
template <std::size_t W>
struct Row {
    std::array<std::uint64_t, W> words{};

    friend constexpr Row operator^(Row a, const Row& b) {
        for (std::size_t w = 0; w < W; ++w) {
            a.words[w] ^= b.words[w];
        }
        return a;
    }

    friend constexpr Row operator&(Row a, const Row& b) {
        for (std::size_t w = 0; w < W; ++w) {
            a.words[w] &= b.words[w];
        }
        return a;
    }

    friend constexpr Row operator|(Row a, const Row& b) {
        for (std::size_t w = 0; w < W; ++w) {
            a.words[w] |= b.words[w];
        }
        return a;
    }

    friend constexpr Row operator~(Row a) {
        for (std::size_t w = 0; w < W; ++w) {
            a.words[w] = ~a.words[w];
        }
        return a;
    }

    friend constexpr bool operator==(const Row&, const Row&) = default;

    /// True when no bit is set.
    constexpr bool empty() const {
        for (std::size_t w = 0; w < W; ++w) {
            if (words[w]) {
                return false;
            }
        }
        return true;
    }

    /// Bit of site q.
    constexpr int bit(std::size_t q) const {
        return static_cast<int>((words[q / word_bits] >> (q % word_bits)) & 1u);
    }

    /// Sets the bit of site q.
    constexpr void set(std::size_t q) {
        words[q / word_bits] |= std::uint64_t{1} << (q % word_bits);
    }
};

static_assert(sizeof(Row<3>) == 3 * sizeof(std::uint64_t), "a row must have the memory of its words");

/// Number of set bits of a row, summed over its words.
template <std::size_t W>
constexpr int weight(const Row<W>& row) {
    int count = 0;
    for (std::size_t w = 0; w < W; ++w) {
        count += std::popcount(row.words[w]);
    }
    return count;
}

/// Parity |a & m| mod 2.
template <std::size_t W>
constexpr int parity_and(const Row<W>& a, const Row<W>& m) {
    std::uint64_t folded = 0;
    for (std::size_t w = 0; w < W; ++w) {
        folded ^= a.words[w] & m.words[w];
    }
    return std::popcount(folded) & 1;
}

/// True when the code of a is below the code of b; word W - 1 is compared first.
template <std::size_t W>
constexpr bool less(const Row<W>& a, const Row<W>& b) {
    for (std::size_t w = W; w-- > 0;) {
        if (a.words[w] != b.words[w]) {
            return a.words[w] < b.words[w];
        }
    }
    return false;
}

/// The row of the site set by bit string `bits` (values 0 and 1, site 0 first).
template <std::size_t W>
Row<W> pack(std::span<const std::uint8_t> bits) {
    if (bits.size() > W * word_bits || n_words(bits.size()) != W) {
        throw std::invalid_argument("pack: " + std::to_string(bits.size()) + " sites do not fit " + std::to_string(W) + " words exactly");
    }
    Row<W> row;
    for (std::size_t q = 0; q < bits.size(); ++q) {
        if (bits[q] > 1) {
            throw std::invalid_argument("pack: bits must be 0 or 1");
        }
        if (bits[q]) {
            row.set(q);
        }
    }
    return row;
}

/// True when no bit at site n_sites or above is set and the row has the words of n_sites sites.
template <std::size_t W>
constexpr bool is_packed(const Row<W>& row, std::size_t n_sites) {
    if (n_sites < 1 || n_words(n_sites) != W) {
        return false;
    }
    const std::uint64_t spare = ~low_mask(n_sites - word_bits * (W - 1));
    return (row.words[W - 1] & spare) == 0;
}

/// First index of rows sorted by their codes whose row is not below q, in [0, K].
template <std::size_t W>
std::size_t searchsorted(std::span<const Row<W>> sorted, const Row<W>& q) {
    std::size_t low     = 0;
    std::size_t high    = sorted.size();
    while (low < high) {
        const std::size_t middle = low + (high - low) / 2;
        if (less(sorted[middle], q)) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    return low;
}

/// Index of q among distinct rows sorted by their codes, or -1 when q is absent.
template <std::size_t W>
std::ptrdiff_t search(std::span<const Row<W>> sorted, const Row<W>& q) {
    const std::size_t position = searchsorted(sorted, q);
    if (position < sorted.size() && sorted[position] == q) {
        return static_cast<std::ptrdiff_t>(position);
    }
    return -1;
}

/// The product P(x1, z1) P(x2, z2) = i^k P(x3, z3) of Pauli strings (docs/spec.md, Pauli strings).
template <std::size_t W>
struct PauliProduct {
    Row<W>  x;
    Row<W>  z;
    int     k;
};

template <std::size_t W>
constexpr PauliProduct<W> multiply(const Row<W>& x1, const Row<W>& z1, const Row<W>& x2, const Row<W>& z2) {
    const Row<W> x3 = x1 ^ x2;
    const Row<W> z3 = z1 ^ z2;
    // Z^{z1} X^{x2} = (-1)^{|z1 & x2|} X^{x2} Z^{z1} and P = i^{|x & z|} X^x Z^z; the sum is reduced modulo 4.
    const int k     = ((weight(x1 & z1) + weight(x2 & z2) - weight(x3 & z3) + 2 * weight(z1 & x2)) % 4 + 4) % 4;
    return {x3, z3, k};
}

}  // namespace general_binary

// -----------------------------------------------
//! EOF
// -----------------------------------------------
