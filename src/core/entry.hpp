#pragma once

#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <string>

#include <mpi.h>

#include "cli.hpp"
#include "distribution.hpp"
#include "runner.hpp"

namespace benchmark {

[[noreturn]] inline void abort_job()
{
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        std::exit(EXIT_FAILURE);
}

inline std::optional<Options> parse_and_handle(int argc, char *argv[], const BenchmarkSpec &spec, int rank)
{
        try {
                Options options = parse_options(argc, argv, spec);
                if (options.help) {
                        if (rank == 0) {
                                print_help(spec, std::cout);
                        }
                        return std::nullopt;
                }
                return options;
        } catch (const CliError &e) {
                if (rank == 0) {
                        std::cerr << "ERROR: " << e.what() << std::endl;
                        print_help(spec, std::cerr);
                }
                abort_job();
        }
}

inline void check_world_size(int rank, int csize)
{
        if (csize < 2) {
                if (rank == 0) {
                        std::cerr << "ERROR: Need more than one process." << std::endl;
                }
                abort_job();
        }
}

template <typename Adapter> void run_adapter(Adapter &adapter, const Options &options, int rank, int csize)
{
        BenchmarkRunner<Adapter> runner(adapter, options, rank, csize);
        runner.run(options.timeout);
        runner.save_latencies(options.output, options.verbose);
}

template <template <typename> class AdapterTemplate>
int run_distribution(int argc, char *argv[], const BenchmarkSpec &spec)
{
        int rank = 0;
        int csize = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &csize);

        const auto options = parse_and_handle(argc, argv, spec, rank);
        if (!options) {
                return EXIT_SUCCESS;
        }
        check_world_size(rank, csize);

        try {
                Distribution distribution = load_distribution(options->messages, rank, csize);

                if (options->dtype == "double") {
                        AdapterTemplate<double> adapter(distribution, rank, csize);
                        run_adapter(adapter, *options, rank, csize);
                } else if (options->dtype == "int") {
                        AdapterTemplate<int> adapter(distribution, rank, csize);
                        run_adapter(adapter, *options, rank, csize);
                } else {
                        AdapterTemplate<char> adapter(distribution, rank, csize);
                        run_adapter(adapter, *options, rank, csize);
                }
        } catch (const std::exception &e) {
                if (rank == 0) {
                        std::cerr << "ERROR: " << e.what() << std::endl;
                }
                abort_job();
        }

        return EXIT_SUCCESS;
}

template <template <typename> class AdapterTemplate> int run_m2m(int argc, char *argv[], const BenchmarkSpec &spec)
{
        int rank = 0;
        int csize = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &csize);

        const auto options = parse_and_handle(argc, argv, spec, rank);
        if (!options) {
                return EXIT_SUCCESS;
        }
        check_world_size(rank, csize);

        try {
                M2mDistribution distribution = load_m2m_distribution(options->messages, rank, csize);

                if (options->dtype == "double") {
                        AdapterTemplate<double> adapter(distribution, rank, csize);
                        run_adapter(adapter, *options, rank, csize);
                } else if (options->dtype == "int") {
                        AdapterTemplate<int> adapter(distribution, rank, csize);
                        run_adapter(adapter, *options, rank, csize);
                } else {
                        AdapterTemplate<char> adapter(distribution, rank, csize);
                        run_adapter(adapter, *options, rank, csize);
                }
        } catch (const std::exception &e) {
                if (rank == 0) {
                        std::cerr << "ERROR: " << e.what() << std::endl;
                }
                abort_job();
        }

        return EXIT_SUCCESS;
}

template <template <typename> class AdapterTemplate> int run_bcast(int argc, char *argv[], const BenchmarkSpec &spec)
{
        int rank = 0;
        int csize = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &csize);

        const auto options = parse_and_handle(argc, argv, spec, rank);
        if (!options) {
                return EXIT_SUCCESS;
        }
        check_world_size(rank, csize);

        try {
                const int message_size = load_message_size(options->messages, rank);

                if (options->dtype == "double") {
                        AdapterTemplate<double> adapter(message_size, rank, csize);
                        run_adapter(adapter, *options, rank, csize);
                } else if (options->dtype == "int") {
                        AdapterTemplate<int> adapter(message_size, rank, csize);
                        run_adapter(adapter, *options, rank, csize);
                } else {
                        AdapterTemplate<char> adapter(message_size, rank, csize);
                        run_adapter(adapter, *options, rank, csize);
                }
        } catch (const std::exception &e) {
                if (rank == 0) {
                        std::cerr << "ERROR: " << e.what() << std::endl;
                }
                abort_job();
        }

        return EXIT_SUCCESS;
}

template <template <typename> class AdapterTemplate> int run_probe(int argc, char *argv[], const BenchmarkSpec &spec)
{
        int rank = 0;
        int csize = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &csize);

        const auto options = parse_and_handle(argc, argv, spec, rank);
        if (!options) {
                return EXIT_SUCCESS;
        }
        check_world_size(rank, csize);

        try {
                constexpr std::size_t probe_iterations = 100'000;
                if (options->dtype == "double") {
                        AdapterTemplate<double> adapter(0, rank, csize);
                        BenchmarkRunner<AdapterTemplate<double>> runner(
                            adapter, *options, rank, csize, probe_iterations);
                        runner.run(options->timeout);
                        if (rank == 0) {
                                const LocalStats stats = runner.global_stats();
                                std::cout << "Harness overhead: iterations=" << runner.iterations()
                                          << " avg_us=" << stats.avg * 1e6
                                          << " total_s=" << stats.avg * static_cast<double>(runner.iterations())
                                          << std::endl;
                        }
                } else if (options->dtype == "int") {
                        AdapterTemplate<int> adapter(0, rank, csize);
                        BenchmarkRunner<AdapterTemplate<int>> runner(adapter, *options, rank, csize, probe_iterations);
                        runner.run(options->timeout);
                        if (rank == 0) {
                                const LocalStats stats = runner.global_stats();
                                std::cout << "Harness overhead: iterations=" << runner.iterations()
                                          << " avg_us=" << stats.avg * 1e6
                                          << " total_s=" << stats.avg * static_cast<double>(runner.iterations())
                                          << std::endl;
                        }
                } else {
                        AdapterTemplate<char> adapter(0, rank, csize);
                        BenchmarkRunner<AdapterTemplate<char>> runner(adapter, *options, rank, csize, probe_iterations);
                        runner.run(options->timeout);
                        if (rank == 0) {
                                const LocalStats stats = runner.global_stats();
                                std::cout << "Harness overhead: iterations=" << runner.iterations()
                                          << " avg_us=" << stats.avg * 1e6
                                          << " total_s=" << stats.avg * static_cast<double>(runner.iterations())
                                          << std::endl;
                        }
                }
        } catch (const std::exception &e) {
                if (rank == 0) {
                        std::cerr << "ERROR: " << e.what() << std::endl;
                }
                abort_job();
        }

        return EXIT_SUCCESS;
}

} // namespace benchmark
