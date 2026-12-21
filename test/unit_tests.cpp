#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cli.hpp"
#include "core/datatype.hpp"
#include "core/distribution.hpp"
#include "core/runner.hpp"
#include "core/stats.hpp"

namespace {

int failures = 0;

void expect(bool condition, const std::string &message)
{
        if (!condition) {
                ++failures;
                std::cerr << "FAIL: " << message << std::endl;
        }
}

template <typename Fn> void expect_throws(Fn &&fn, const std::string &message)
{
        try {
                fn();
        } catch (const std::exception &) {
                return;
        }
        expect(false, message);
}

std::filesystem::path write_temp(const std::string &name, const std::string &content)
{
        const auto path = std::filesystem::temp_directory_path() / ("mpi_benchmark_unit_" + name);
        std::ofstream file(path, std::ios::trunc);
        file << content;
        return path;
}

} // namespace

int main()
{
        using namespace benchmark;

        // Single-pass local statistics over preallocated start/stop pairs.
        {
                const std::vector<double> timestamps = {1.0, 1.1, 2.0, 2.2, 3.0, 3.3};
                const LocalStats stats = compute_local_stats(timestamps.data(), 3);
                expect(std::abs(stats.min - 0.1) < 1e-12, "min latency");
                expect(std::abs(stats.max - 0.3) < 1e-12, "max latency");
                expect(std::abs(stats.avg - 0.2) < 1e-12, "avg latency");
        }
        {
                const LocalStats stats = compute_local_stats(nullptr, 0);
                expect(stats.min == 0.0 && stats.max == 0.0 && stats.avg == 0.0, "empty stats are zero");
        }

        // Iteration-count consistency validation.
        {
                validate_iteration_counts({7, 7, 7});
                expect_throws([] { validate_iteration_counts({7, 8, 7}); }, "iteration count mismatch rejected");
                expect_throws([] { validate_iteration_counts({}); }, "empty iteration count list rejected");
        }

        // Datatype trait mapping.
        expect(mpi_datatype<char>() == MPI_CHAR, "char maps to MPI_CHAR");
        expect(mpi_datatype<int>() == MPI_INT, "int maps to MPI_INT");
        expect(mpi_datatype<double>() == MPI_DOUBLE, "double maps to MPI_DOUBLE");

        // Common CLI parsing and validation.
        {
                std::vector<std::string> args = {
                    "scatterv", "-m", "in.csv", "-o", "out.csv", "-t", "2.5", "-d", "int", "-v"};
                std::vector<char *> argv;
                for (auto &arg : args) {
                        argv.push_back(arg.data());
                }
                const BenchmarkSpec spec = {"scatterv", "Specify file with messages"};
                const Options options = parse_options(static_cast<int>(argv.size()), argv.data(), spec);
                expect(options.messages == "in.csv", "messages path parsed");
                expect(options.output == "out.csv", "output path parsed");
                expect(options.timeout == 2.5, "timeout parsed");
                expect(options.dtype == "int", "dtype parsed");
                expect(options.verbose, "verbose flag parsed");

                args = {"scatterv", "--timeout", "abc"};
                argv.clear();
                for (auto &arg : args) {
                        argv.push_back(arg.data());
                }
                expect_throws([&] { (void)parse_options(static_cast<int>(argv.size()), argv.data(), spec); },
                              "non-numeric timeout rejected");

                args = {"scatterv", "--timeout", "0"};
                argv.clear();
                for (auto &arg : args) {
                        argv.push_back(arg.data());
                }
                expect_throws([&] { (void)parse_options(static_cast<int>(argv.size()), argv.data(), spec); },
                              "zero timeout rejected");

                args = {"scatterv", "--dtype", "bogus"};
                argv.clear();
                for (auto &arg : args) {
                        argv.push_back(arg.data());
                }
                expect_throws([&] { (void)parse_options(static_cast<int>(argv.size()), argv.data(), spec); },
                              "unsupported dtype rejected");

                args = {"scatterv", "--unknown"};
                argv.clear();
                for (auto &arg : args) {
                        argv.push_back(arg.data());
                }
                expect_throws([&] { (void)parse_options(static_cast<int>(argv.size()), argv.data(), spec); },
                              "unknown option rejected");
        }

        // Distribution file parsing and validation.
        const auto good = write_temp("good.csv", "10,20,30,40\n");
        const auto counts = read_counts_file(good.string(), 4);
        expect(counts == std::vector<int>({10, 20, 30, 40}), "valid one-row distribution parsed");

        const auto wrong_columns = write_temp("wrong_columns.csv", "1,2,3\n");
        expect_throws([&] { (void)read_counts_file(wrong_columns.string(), 4); }, "wrong column count rejected");

        const auto negative = write_temp("negative.csv", "1,2,-3,4\n");
        expect_throws([&] { (void)read_counts_file(negative.string(), 4); }, "negative count rejected");

        const auto malformed = write_temp("malformed.csv", "1,2,three,4\n");
        expect_throws([&] { (void)read_counts_file(malformed.string(), 4); }, "malformed count rejected");

        const auto extra_line = write_temp("extra_line.csv", "1,2,3,4\n5,6,7,8\n");
        expect_throws([&] { (void)read_counts_file(extra_line.string(), 4); }, "extra rows rejected");

        expect_throws([&] { (void)read_counts_file((good.parent_path() / "does_not_exist.csv").string(), 4); },
                      "missing file rejected");

        // Broadcast length file parsing.
        const auto size = write_temp("bcast.txt", "  1024 \n");
        expect(read_message_size_file(size.string()) == 1024, "broadcast length parsed");
        const auto bad_size = write_temp("bcast_bad.txt", "1024 2048\n");
        expect_throws([&] { (void)read_message_size_file(bad_size.string()); }, "extra broadcast tokens rejected");
        const auto neg_size = write_temp("bcast_neg.txt", "-1\n");
        expect_throws([&] { (void)read_message_size_file(neg_size.string()); }, "negative broadcast length rejected");

        // Many-to-many matrix parsing.
        const auto matrix = write_temp("matrix.csv", "1,2\n3,4\n");
        expect(read_m2m_file(matrix.string(), 2) == std::vector<int>({1, 2, 3, 4}), "m2m matrix parsed");
        const auto bad_matrix = write_temp("matrix_bad.csv", "1,2\n3\n");
        expect_throws([&] { (void)read_m2m_file(bad_matrix.string(), 2); }, "ragged m2m matrix rejected");

        std::error_code ec;
        std::filesystem::remove(good, ec);
        std::filesystem::remove(wrong_columns, ec);
        std::filesystem::remove(negative, ec);
        std::filesystem::remove(malformed, ec);
        std::filesystem::remove(extra_line, ec);
        std::filesystem::remove(size, ec);
        std::filesystem::remove(bad_size, ec);
        std::filesystem::remove(neg_size, ec);
        std::filesystem::remove(matrix, ec);
        std::filesystem::remove(bad_matrix, ec);

        if (failures != 0) {
                std::cerr << failures << " unit test(s) failed" << std::endl;
                return EXIT_FAILURE;
        }
        std::cout << "All unit tests passed" << std::endl;
        return EXIT_SUCCESS;
}
