#pragma once

#include <algorithm>
#include <cctype>
#include <charconv>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <mpi.h>

namespace benchmark {

struct Distribution {
        std::vector<int> counts;
        std::vector<int> displs;
        int total = 0;

        void finalize()
        {
                const long long sum = std::accumulate(counts.begin(), counts.end(), 0LL);
                if (sum > std::numeric_limits<int>::max()) {
                        throw std::runtime_error("Message distribution is too large for MPI counts");
                }
                total = static_cast<int>(sum);
                displs.assign(counts.size(), 0);
                for (std::size_t i = 1; i < counts.size(); ++i) {
                        displs[i] = displs[i - 1] + counts[i - 1];
                }
        }
};

struct M2mDistribution {
        int csize = 0;
        std::vector<int> matrix;

        int at(int sender, int receiver) const
        {
                return matrix[static_cast<std::size_t>(sender) * static_cast<std::size_t>(csize) +
                              static_cast<std::size_t>(receiver)];
        }
};

inline std::string_view trim(std::string_view value)
{
        const auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
        while (!value.empty() && is_space(static_cast<unsigned char>(value.front()))) {
                value.remove_prefix(1);
        }
        while (!value.empty() && is_space(static_cast<unsigned char>(value.back()))) {
                value.remove_suffix(1);
        }
        return value;
}

inline int parse_nonnegative_int(std::string_view token, const std::string &filename)
{
        token = trim(token);
        if (token.empty()) {
                throw std::runtime_error("Empty integer in " + filename);
        }

        int value = 0;
        const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), value);
        if (ec != std::errc{} || ptr != token.data() + token.size() || value < 0) {
                throw std::runtime_error("Invalid non-negative integer '" + std::string(token) + "' in " + filename);
        }
        return value;
}

inline std::vector<int> parse_counts_row(std::string_view line, const std::string &filename)
{
        std::vector<int> values;
        std::size_t start = 0;
        while (true) {
                const std::size_t comma = line.find(',', start);
                const std::size_t end = comma == std::string_view::npos ? line.size() : comma;
                values.push_back(parse_nonnegative_int(line.substr(start, end - start), filename));
                if (comma == std::string_view::npos) {
                        break;
                }
                start = comma + 1;
        }
        return values;
}

inline std::vector<int> read_counts_file(const std::string &filename, int csize)
{
        std::ifstream file(filename);
        if (!file) {
                throw std::runtime_error("Could not open file " + filename);
        }

        std::string line;
        if (!std::getline(file, line)) {
                throw std::runtime_error("Could not read line " + filename);
        }

        std::vector<int> counts = parse_counts_row(line, filename);

        std::string rest;
        while (std::getline(file, rest)) {
                const auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
                if (!std::all_of(rest.begin(), rest.end(), is_space)) {
                        throw std::runtime_error("Unexpected extra data in " + filename);
                }
        }

        if (static_cast<int>(counts.size()) != csize) {
                throw std::runtime_error("Number of columns (" + std::to_string(counts.size()) +
                                         ") does not match number of processes (" + std::to_string(csize) + ").");
        }

        const long long total = std::accumulate(counts.begin(), counts.end(), 0LL);
        if (total > std::numeric_limits<int>::max()) {
                throw std::runtime_error("Message distribution in " + filename + " is too large");
        }
        return counts;
}

inline std::vector<int> read_m2m_file(const std::string &filename, int csize)
{
        if (csize <= 0 ||
            static_cast<long long>(csize) * static_cast<long long>(csize) > std::numeric_limits<int>::max()) {
                throw std::runtime_error("Matrix dimensions too large for " + filename);
        }

        std::ifstream file(filename);
        if (!file) {
                throw std::runtime_error("Could not open file " + filename);
        }

        std::vector<int> matrix;
        matrix.reserve(static_cast<std::size_t>(csize) * static_cast<std::size_t>(csize));
        std::vector<long long> column_totals(static_cast<std::size_t>(csize), 0);

        int rows = 0;
        std::string line;
        while (std::getline(file, line)) {
                const auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
                if (std::all_of(line.begin(), line.end(), is_space)) {
                        continue;
                }
                if (rows >= csize) {
                        throw std::runtime_error("Too many rows in " + filename);
                }

                const std::vector<int> row = parse_counts_row(line, filename);
                if (static_cast<int>(row.size()) != csize) {
                        throw std::runtime_error("Number of columns (" + std::to_string(row.size()) +
                                                 ") does not match number of processes (" + std::to_string(csize) +
                                                 ") in " + filename);
                }

                long long row_total = 0;
                for (int c = 0; c < csize; ++c) {
                        row_total += row[static_cast<std::size_t>(c)];
                        column_totals[static_cast<std::size_t>(c)] += row[static_cast<std::size_t>(c)];
                }
                if (row_total > std::numeric_limits<int>::max()) {
                        throw std::runtime_error("Matrix row total in " + filename + " is too large");
                }
                matrix.insert(matrix.end(), row.begin(), row.end());
                ++rows;
        }

        if (rows != csize) {
                throw std::runtime_error("Number of rows (" + std::to_string(rows) +
                                         ") does not match number of processes (" + std::to_string(csize) + ") in " +
                                         filename);
        }
        for (long long total : column_totals) {
                if (total > std::numeric_limits<int>::max()) {
                        throw std::runtime_error("Matrix column total in " + filename + " is too large");
                }
        }
        return matrix;
}

inline int read_message_size_file(const std::string &filename)
{
        std::ifstream file(filename);
        if (!file) {
                throw std::runtime_error("Could not open file " + filename);
        }

        std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        const std::string_view token = trim(content);
        if (token.empty()) {
                throw std::runtime_error("Could not read broadcast length from " + filename);
        }
        return parse_nonnegative_int(token, filename);
}

inline Distribution load_distribution(const std::string &filename, int rank, int csize)
{
        Distribution distribution;
        distribution.counts.assign(csize, 0);

        int ok = 1;
        std::string error;
        if (rank == 0) {
                try {
                        distribution.counts = read_counts_file(filename, csize);
                } catch (const std::exception &e) {
                        ok = 0;
                        error = e.what();
                }
        }

        MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!ok) {
                throw std::runtime_error(error);
        }

        MPI_Bcast(distribution.counts.data(), csize, MPI_INT, 0, MPI_COMM_WORLD);
        distribution.finalize();
        return distribution;
}

inline M2mDistribution load_m2m_distribution(const std::string &filename, int rank, int csize)
{
        M2mDistribution distribution;
        distribution.csize = csize;
        distribution.matrix.assign(static_cast<std::size_t>(csize) * static_cast<std::size_t>(csize), 0);

        int ok = 1;
        std::string error;
        if (rank == 0) {
                try {
                        distribution.matrix = read_m2m_file(filename, csize);
                } catch (const std::exception &e) {
                        ok = 0;
                        error = e.what();
                }
        }

        MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!ok) {
                throw std::runtime_error(error);
        }

        if (static_cast<long long>(csize) * static_cast<long long>(csize) > std::numeric_limits<int>::max()) {
                throw std::runtime_error("Matrix dimensions too large for MPI broadcast");
        }
        const int cells = csize * csize;
        MPI_Bcast(distribution.matrix.data(), cells, MPI_INT, 0, MPI_COMM_WORLD);
        return distribution;
}

inline int load_message_size(const std::string &filename, int rank)
{
        int message_size = 0;
        int ok = 1;
        std::string error;
        if (rank == 0) {
                try {
                        message_size = read_message_size_file(filename);
                } catch (const std::exception &e) {
                        ok = 0;
                        error = e.what();
                }
        }

        MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!ok) {
                throw std::runtime_error(error);
        }

        MPI_Bcast(&message_size, 1, MPI_INT, 0, MPI_COMM_WORLD);
        return message_size;
}

} // namespace benchmark
