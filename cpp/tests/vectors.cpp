/**
 * @file vectors.cpp
 * @brief Runs every case of vectors/cases.txt against the C++ header and reports the cases that fail.
 *
 * Usage: general_binary_vectors <path to cases.txt>. The exit status is the number of failed cases, at most 255.
 *
 * -----------------------------------------------
 * Author          : Maks Kliczkowski
 * File            : cpp/tests/vectors.cpp
 * -----------------------------------------------
 */

#include <general_binary/packed.hpp>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace gb = general_binary;

namespace {

// -----------------------------------------------
// Parsing
// -----------------------------------------------

/**
 * @brief Splits a line into fields and trims the spaces around each.
 * @param text The line.
 * @param separator The field separator.
 * @return The fields.
 */
std::vector<std::string> split(const std::string& text, char separator)
{
    std::vector<std::string> parts;
    std::stringstream stream(text);
    std::string part;
    while (std::getline(stream, part, separator))
    {
        const auto first    = part.find_first_not_of(' ');
        const auto last     = part.find_last_not_of(' ');
        parts.push_back(first == std::string::npos ? std::string{} : part.substr(first, last - first + 1));
    }
    return parts;
}

/**
 * @brief Reads space-separated hexadecimal words.
 * @param text The field.
 * @return The words, in the order written.
 */
std::vector<std::uint64_t> words_of(const std::string& text)
{
    std::vector<std::uint64_t> words;
    std::stringstream stream(text);
    std::string word;
    while (stream >> word)
        words.push_back(std::stoull(word, nullptr, 16));
    return words;
}

/**
 * @brief Takes one row from a list of words.
 * @param words The words.
 * @param offset The index of the row's first word.
 * @return The row of words offset .. offset + W - 1.
 */
template <std::size_t W>
gb::Row<W> row_of(const std::vector<std::uint64_t>& words, std::size_t offset = 0)
{
    gb::Row<W> row;
    for (std::size_t w = 0; w < W; ++w)
        row.words[w] = words.at(offset + w);
    return row;
}

// -----------------------------------------------
// Cases
// -----------------------------------------------

/**
 * @brief Runs one case of an operation on rows of W words.
 * @param f The fields of the case. f[0] is the operation, f[1] is N.
 * @return True when the case passes.
 * @throws std::runtime_error for an unknown operation.
 */
template <std::size_t W>
bool run_rows(const std::vector<std::string>& f)
{
    const std::string& op = f[0];
    if (op == "pack")
    {
        std::vector<std::uint8_t> bits;
        for (char c : f[2])
            bits.push_back(static_cast<std::uint8_t>(c - '0'));
        return gb::pack<W>(bits) == row_of<W>(words_of(f[3]));
    }

    if (op == "parity_and")
        return gb::parity_and(row_of<W>(words_of(f[2])), row_of<W>(words_of(f[3]))) == std::stoi(f[4]);

    if (op == "less")
        return gb::less(row_of<W>(words_of(f[2])), row_of<W>(words_of(f[3]))) == (f[4] == "1");

    if (op == "search" || op == "searchsorted")
    {
        // f[2] is the number of rows K, f[3] their K W words.
        const std::size_t count = std::stoul(f[2]);
        const auto words        = words_of(f[3]);
        std::vector<gb::Row<W>> sorted;
        for (std::size_t k = 0; k < count; ++k)
            sorted.push_back(row_of<W>(words, k * W));

        const auto query = row_of<W>(words_of(f[4]));
        if (op == "search")
            return gb::search<W>(sorted, query) == std::stol(f[5]);
        return static_cast<long>(gb::searchsorted<W>(sorted, query)) == std::stol(f[5]);
    }

    if (op == "multiply")
    {
        const auto product = gb::multiply(row_of<W>(words_of(f[2])), row_of<W>(words_of(f[3])), row_of<W>(words_of(f[4])), row_of<W>(words_of(f[5])));
        return product.x == row_of<W>(words_of(f[6])) && product.z == row_of<W>(words_of(f[7])) && product.k == std::stoi(f[8]);
    }

    throw std::runtime_error("unknown operation " + op);
}

/**
 * @brief Runs one case of any operation.
 * @param f The fields of the case.
 * @return True when the case passes.
 * @throws std::runtime_error for an unknown operation or a row of more than 4 words.
 */
bool run_case(const std::vector<std::string>& f)
{
    // Word operations have no N.
    const std::string& op = f[0];
    if (op == "popcount")
        return gb::popcount(std::stoull(f[1], nullptr, 16)) == std::stoi(f[2]);
    if (op == "parity")
        return gb::parity(std::stoull(f[1], nullptr, 16)) == std::stoi(f[2]);
    if (op == "low_mask")
        return gb::low_mask(std::stoul(f[1])) == std::stoull(f[2], nullptr, 16);

    // A check case may have the wrong number of words, so it cannot be read into a Row<W> and is checked on the words directly.
    const std::size_t n_sites = std::stoul(f[1]);
    if (op == "check")
    {
        const auto words = words_of(f[2]);
        bool packed      = words.size() == gb::n_words(n_sites);
        if (packed)
        {
            const std::uint64_t spare = ~gb::low_mask(n_sites - gb::word_bits * (words.size() - 1));
            packed = (words.back() & spare) == 0;
        }
        return packed == (f[3] == "ok");
    }

    // W is a template parameter, so each word count needs its own instantiation.
    switch (gb::n_words(n_sites))
    {
        case 1:
            return run_rows<1>(f);
        case 2:
            return run_rows<2>(f);
        case 3:
            return run_rows<3>(f);
        case 4:
            return run_rows<4>(f);
        default:
            throw std::runtime_error("the runner handles up to 4 words");
    }
}

}  // namespace

/**
 * @brief Runs every case of the file and prints the number that pass.
 * @param argc Number of command-line arguments.
 * @param argv The program name, then the path to cases.txt.
 * @return The number of failed cases, at most 255, or 2 for a usage error.
 */
int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "usage: general_binary_vectors <cases.txt>\n";
        return 2;
    }

    std::ifstream file(argv[1]);
    if (!file)
    {
        std::cerr << "cannot open " << argv[1] << "\n";
        return 2;
    }

    std::string line;
    int cases   = 0;
    int failed  = 0;
    while (std::getline(file, line))
    {
        if (line.empty() || line[0] == '#')
            continue;

        ++cases;
        if (!run_case(split(line, '|')))
        {
            ++failed;
            std::cerr << "FAILED: " << line << "\n";
        }
    }
    std::cout << cases - failed << " of " << cases << " cases pass\n";
    return std::min(failed, 255);
}

// -----------------------------------------------
//! EOF
// -----------------------------------------------
