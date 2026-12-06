/**
 * @file packed.hpp
 * @brief Packed rows of two-level sites: the layout and the operations of docs/spec.md.
 *
 * A row of N sites is W = ceil(N / 64) words of uint64. Site q is bit q mod 64 of word floor(q / 64), and the bits at and above N are
 * zero. Rows are ordered by their code sum_q b_q 2^q, so word W - 1 is compared first. W is a template parameter, so a row is a
 * fixed-size value with no heap allocation.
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

// -----------------------------------------------
// Words
// -----------------------------------------------

/// Bits per word of a row.
inline constexpr std::size_t word_bits = 64;

/**
 * @brief The number of words of a row, W = ceil(N / 64).
 * @param n_sites Number of sites N.
 * @return W.
 * @throws std::invalid_argument when N = 0.
 */
constexpr std::size_t n_words(std::size_t n_sites)
{
    if (n_sites < 1)
        throw std::invalid_argument("n_sites must be positive");
    return (n_sites + word_bits - 1) / word_bits;
}

/**
 * @brief The number of set bits of a word.
 * @param word The word.
 * @return The count, 0 to 64.
 */
constexpr int popcount(std::uint64_t word)
{
    return std::popcount(word);
}

/**
 * @brief The number of set bits of a word, modulo 2.
 * @param word The word.
 * @return 0 or 1.
 */
constexpr int parity(std::uint64_t word)
{
    return std::popcount(word) & 1;
}

/**
 * @brief The word with the lowest n bits set.
 * @param n Number of bits, 0 to 64.
 * @return The mask. A shift by 64 is undefined in C++, so n = 64 is a separate case.
 * @throws std::invalid_argument when n > 64.
 */
constexpr std::uint64_t low_mask(std::size_t n)
{
    if (n > word_bits)
        throw std::invalid_argument("low_mask needs n <= 64");
    return n == word_bits ? ~std::uint64_t{0} : (std::uint64_t{1} << n) - 1;
}

// -----------------------------------------------
// Row
// -----------------------------------------------

/**
 * @brief A packed row of W words, word 0 first.
 *
 * A plain aggregate of W uint64. So K rows in a contiguous array have the memory of a (K, W) row-major array of uint64, the layout
 * of the Python implementation.
 */
template <std::size_t W>
struct Row {
    std::array<std::uint64_t, W> words{};

    /// Bitwise XOR, word by word.
    friend constexpr Row operator^(Row a, const Row& b)
    {
        for (std::size_t w = 0; w < W; ++w)
            a.words[w] ^= b.words[w];
        return a;
    }

    /// Bitwise AND, word by word.
    friend constexpr Row operator&(Row a, const Row& b)
    {
        for (std::size_t w = 0; w < W; ++w)
            a.words[w] &= b.words[w];
        return a;
    }

    /// Bitwise OR, word by word.
    friend constexpr Row operator|(Row a, const Row& b)
    {
        for (std::size_t w = 0; w < W; ++w)
            a.words[w] |= b.words[w];
        return a;
    }

    /// Bitwise complement. It also sets the bits above the last site, so mask the result before it is used as a row.
    friend constexpr Row operator~(Row a)
    {
        for (std::size_t w = 0; w < W; ++w)
            a.words[w] = ~a.words[w];
        return a;
    }

    friend constexpr bool operator==(const Row&, const Row&) = default;

    /**
     * @brief Whether no bit is set.
     * @return True for the zero row.
     */
    constexpr bool empty() const
    {
        for (std::size_t w = 0; w < W; ++w)
            if (words[w])
                return false;
        return true;
    }

    /**
     * @brief The bit of one site.
     * @param q The site.
     * @return 0 or 1.
     */
    constexpr int bit(std::size_t q) const
    {
        return static_cast<int>((words[q / word_bits] >> (q % word_bits)) & 1u);
    }

    /**
     * @brief Sets the bit of one site to 1.
     * @param q The site.
     */
    constexpr void set(std::size_t q)
    {
        words[q / word_bits] |= std::uint64_t{1} << (q % word_bits);
    }
};

// A row must have exactly the memory of its words, or an array of rows is not a (K, W) array.
static_assert(sizeof(Row<3>) == 3 * sizeof(std::uint64_t), "a row must have the memory of its words");

// -----------------------------------------------
// Row operations
// -----------------------------------------------

/**
 * @brief The number of set bits of a row, |a|.
 * @param row The row.
 * @return The sum of the counts of its words.
 */
template <std::size_t W>
constexpr int weight(const Row<W>& row)
{
    int count = 0;
    for (std::size_t w = 0; w < W; ++w)
        count += std::popcount(row.words[w]);
    return count;
}

/**
 * @brief The parity |a & m| mod 2, for example a fermion sign.
 * @param a The row.
 * @param m The mask.
 * @return 0 or 1.
 */
template <std::size_t W>
constexpr int parity_and(const Row<W>& a, const Row<W>& m)
{
    // The parity of a sum is the parity of the XOR, so one popcount is enough.
    std::uint64_t folded = 0;
    for (std::size_t w = 0; w < W; ++w)
        folded ^= a.words[w] & m.words[w];
    return std::popcount(folded) & 1;
}

/**
 * @brief Whether the code of a is below the code of b.
 * @param a The first row.
 * @param b The second row.
 * @return True when c(a) < c(b). Word W - 1 holds the highest bits, so it is compared first.
 */
template <std::size_t W>
constexpr bool less(const Row<W>& a, const Row<W>& b)
{
    for (std::size_t w = W; w-- > 0;)
        if (a.words[w] != b.words[w])
            return a.words[w] < b.words[w];
    return false;
}

/**
 * @brief The row of a bit string.
 * @param bits The bits, 0 or 1, site 0 first. Their number is N.
 * @return The row.
 * @throws std::invalid_argument when N does not give W words, or a bit is not 0 or 1.
 */
template <std::size_t W>
Row<W> pack(std::span<const std::uint8_t> bits)
{
    if (bits.size() > W * word_bits || n_words(bits.size()) != W)
        throw std::invalid_argument("pack: " + std::to_string(bits.size()) + " sites do not fit " + std::to_string(W) + " words exactly");

    Row<W> row;
    for (std::size_t q = 0; q < bits.size(); ++q)
    {
        if (bits[q] > 1)
            throw std::invalid_argument("pack: bits must be 0 or 1");
        if (bits[q])
            row.set(q);
    }
    return row;
}

/**
 * @brief Whether a row is a valid row of N sites.
 * @param row The row.
 * @param n_sites Number of sites N.
 * @return True when W = ceil(N / 64) and no bit at site N or above is set.
 */
template <std::size_t W>
constexpr bool is_packed(const Row<W>& row, std::size_t n_sites)
{
    if (n_sites < 1 || n_words(n_sites) != W)
        return false;

    // Only the last word can hold sites above N.
    const std::uint64_t spare = ~low_mask(n_sites - word_bits * (W - 1));
    return (row.words[W - 1] & spare) == 0;
}

// -----------------------------------------------
// Search in sorted rows
// -----------------------------------------------

/**
 * @brief The insertion point of a row in rows sorted by code.
 * @param sorted K rows in increasing code.
 * @param q The row to find.
 * @return The first index whose row is not below q, in [0, K].
 */
template <std::size_t W>
std::size_t searchsorted(std::span<const Row<W>> sorted, const Row<W>& q)
{
    std::size_t low     = 0;
    std::size_t high    = sorted.size();
    while (low < high)
    {
        const std::size_t middle = low + (high - low) / 2;
        if (less(sorted[middle], q))
            low = middle + 1;
        else
            high = middle;
    }
    return low;
}

/**
 * @brief The index of a row in distinct rows sorted by code.
 * @param sorted K distinct rows in increasing code.
 * @param q The row to find.
 * @return Its index, or -1 when q is absent.
 */
template <std::size_t W>
std::ptrdiff_t search(std::span<const Row<W>> sorted, const Row<W>& q)
{
    const std::size_t position = searchsorted(sorted, q);
    if (position < sorted.size() && sorted[position] == q)
        return static_cast<std::ptrdiff_t>(position);
    return -1;
}

// -----------------------------------------------
// Pauli strings
// -----------------------------------------------

/// The product P(x1, z1) P(x2, z2) = i^k P(x3, z3) of two Pauli strings (docs/spec.md, Pauli strings).
template <std::size_t W>
struct PauliProduct {
    Row<W> x;
    Row<W> z;
    int k;
};

/**
 * @brief The product of two Pauli strings P(x, z) = i^{|x & z|} X^x Z^z.
 * @param x1 The X part of the left string.
 * @param z1 The Z part of the left string.
 * @param x2 The X part of the right string.
 * @param z2 The Z part of the right string.
 * @return x3 = x1 ^ x2, z3 = z1 ^ z2 and the phase exponent k in [0, 4).
 */
template <std::size_t W>
constexpr PauliProduct<W> multiply(const Row<W>& x1, const Row<W>& z1, const Row<W>& x2, const Row<W>& z2)
{
    const Row<W> x3 = x1 ^ x2;
    const Row<W> z3 = z1 ^ z2;

    // Moving Z^{z1} past X^{x2} gives (-1)^{|z1 & x2|}, that is i^{2 |z1 & x2|}. The other terms undo and redo the factor i^{|x & z|} of
    // each string. The sum can be negative, so it is reduced to [0, 4).
    const int k     = ((weight(x1 & z1) + weight(x2 & z2) - weight(x3 & z3) + 2 * weight(z1 & x2)) % 4 + 4) % 4;
    return {x3, z3, k};
}

}  // namespace general_binary

// -----------------------------------------------
//! EOF
// -----------------------------------------------
