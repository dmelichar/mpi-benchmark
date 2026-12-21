#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <mpi.h>

#include "cli.hpp"
#include "stats.hpp"

namespace benchmark {

// Verify that every rank completed the same number of recorded iterations.
inline void validate_iteration_counts(const std::vector<unsigned long long> &counts)
{
        if (counts.empty()) {
                throw std::runtime_error("No iteration counts to validate");
        }
        for (std::size_t rank = 1; rank < counts.size(); ++rank) {
                if (counts[rank] != counts[0]) {
                        std::ostringstream message;
                        message << "Iteration count mismatch across ranks: rank 0 recorded " << counts[0] << ", rank "
                                << rank << " recorded " << counts[rank];
                        throw std::runtime_error(message.str());
                }
        }
}

inline void ensure_equal_iterations(std::size_t local_iterations, int csize)
{
        if (csize <= 0) {
                throw std::runtime_error("Invalid communicator size while checking iteration counts");
        }
        std::vector<unsigned long long> counts(static_cast<std::size_t>(csize), 0);
        const unsigned long long local = static_cast<unsigned long long>(local_iterations);
        MPI_Allgather(&local, 1, MPI_UNSIGNED_LONG_LONG, counts.data(), 1, MPI_UNSIGNED_LONG_LONG, MPI_COMM_WORLD);
        validate_iteration_counts(counts);
}

template <typename Adapter>
concept CollectiveAdapter = requires(Adapter adapter) {
        { adapter.invoke() } -> std::same_as<void>;
        { adapter.message_count() } -> std::convertible_to<int>;
};

template <CollectiveAdapter Adapter> class BenchmarkRunner {
      public:
        BenchmarkRunner(Adapter &adapter, const Options &options, int rank, int csize,
                        std::size_t max_iterations = default_max_iterations)
            : adapter_(adapter), options_(options), rank_(rank), csize_(csize), max_iterations_(max_iterations)
        {
        }

        void run(double max_seconds)
        {
                // Warm-up: untimed iterations stabilize caches and communication paths.
                MPI_Barrier(MPI_COMM_WORLD);
                for (int i = 0; i < warmup_iterations; ++i) {
                        adapter_.invoke();
                }
                MPI_Barrier(MPI_COMM_WORLD);

                // Calibration: estimate a per-iteration time so the timed phase can use a
                // fixed iteration count agreed before the loop (no per-iteration control traffic).
                const double calibration_start = MPI_Wtime();
                for (int i = 0; i < calibration_iterations; ++i) {
                        adapter_.invoke();
                }
                const double calibration_stop = MPI_Wtime();
                const double local_average = (calibration_stop - calibration_start) / calibration_iterations;

                double max_average = 0.0;
                MPI_Allreduce(&local_average, &max_average, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                max_average = std::max(max_average, minimum_calibration_seconds);

                std::size_t selected_iterations = 0;
                const double estimated_iterations = max_seconds / max_average;
                if (!std::isfinite(estimated_iterations) || estimated_iterations < 1.0) {
                        selected_iterations = 1;
                } else if (estimated_iterations > static_cast<double>(max_iterations_)) {
                        selected_iterations = max_iterations_;
                } else {
                        selected_iterations = static_cast<std::size_t>(estimated_iterations);
                }

                // MPI_Gatherv displacements are ints; keep the gathered timestamp block representable.
                const std::size_t gather_limit =
                    static_cast<std::size_t>(std::numeric_limits<int>::max()) / (2U * static_cast<std::size_t>(csize_));
                if (gather_limit == 0) {
                        throw std::runtime_error("Too many ranks for timestamp gather");
                }
                selected_iterations = std::max<std::size_t>(1, std::min(selected_iterations, gather_limit));

                // Explicitly agree the fixed iteration count before entering the timed loop.
                unsigned long long agreed_iterations =
                    rank_ == 0 ? static_cast<unsigned long long>(selected_iterations) : 0ULL;
                MPI_Bcast(&agreed_iterations, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
                iterations_ = static_cast<std::size_t>(agreed_iterations);

                timestamps_.assign(iterations_ * 2, 0.0);

                MPI_Barrier(MPI_COMM_WORLD);
                double *const timestamps = timestamps_.data();
                for (std::size_t i = 0; i < iterations_; ++i) {
                        const double start = MPI_Wtime();
                        adapter_.invoke();
                        const double stop = MPI_Wtime();
                        timestamps[2 * i] = start;
                        timestamps[2 * i + 1] = stop;
                }
                MPI_Barrier(MPI_COMM_WORLD);

                ensure_equal_iterations(iterations_, csize_);
                local_stats_ = compute_local_stats(timestamps_.data(), iterations_);

                const std::array<double, 3> local = {local_stats_.min, local_stats_.max, local_stats_.avg};
                all_stats_.assign(static_cast<std::size_t>(csize_) * 3, 0.0);
                MPI_Gather(local.data(), 3, MPI_DOUBLE, all_stats_.data(), 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);

                if (rank_ == 0) {
                        global_stats_.min = std::numeric_limits<double>::infinity();
                        global_stats_.max = -std::numeric_limits<double>::infinity();
                        double sum = 0.0;
                        for (int r = 0; r < csize_; ++r) {
                                global_stats_.min = std::min(global_stats_.min, all_stats_[3 * r]);
                                global_stats_.max = std::max(global_stats_.max, all_stats_[3 * r + 1]);
                                sum += all_stats_[3 * r + 2];
                        }
                        global_stats_.avg = sum / static_cast<double>(csize_);

                        if (options_.verbose) {
                                print_report();
                        }
                }
        }

        void save_latencies(const std::string &filename, bool verbose = false)
        {
                if (iterations_ == 0) {
                        throw std::runtime_error("Must run first before saving");
                }

                const int per_rank = static_cast<int>(2 * iterations_);
                std::vector<int> counts(csize_, per_rank);
                std::vector<int> displs(csize_, 0);
                for (int r = 1; r < csize_; ++r) {
                        displs[r] = displs[r - 1] + counts[r - 1];
                }

                std::vector<double> all_timestamps;
                if (rank_ == 0) {
                        all_timestamps.resize(static_cast<std::size_t>(per_rank) * static_cast<std::size_t>(csize_));
                }

                MPI_Gatherv(timestamps_.data(),
                            per_rank,
                            MPI_DOUBLE,
                            rank_ == 0 ? all_timestamps.data() : nullptr,
                            counts.data(),
                            displs.data(),
                            MPI_DOUBLE,
                            0,
                            MPI_COMM_WORLD);

                if (rank_ != 0) {
                        return;
                }

                write_csv(filename, all_timestamps, per_rank);
                if (verbose) {
                        std::cout << "Latencies saved to " << filename << std::endl;
                }
        }

        std::size_t iterations() const { return iterations_; }
        LocalStats local_stats() const { return local_stats_; }
        LocalStats global_stats() const { return global_stats_; }
        const std::vector<double> &timestamps() const { return timestamps_; }

      private:
        static constexpr int warmup_iterations = 5;
        static constexpr int calibration_iterations = 5;
        static constexpr double minimum_calibration_seconds = 1e-9;
        static constexpr std::size_t default_max_iterations = 10'000'000;

        void print_report() const
        {
                // @formatter:off
                std::ostringstream per_rank;
                per_rank << std::left << std::setw(25) << "" << std::setw(25) << "Avg Latency (μs)" << std::setw(25)
                         << "Min Latency (μs)" << std::setw(25) << "Max Latency (μs)" << '\n';
                for (int i = 0; i < csize_; ++i) {
                        per_rank << std::left << std::setw(25) << "Rank " + std::to_string(i) << std::setw(25)
                                 << all_stats_[3 * i + 2] * 1e6 << std::setw(25) << all_stats_[3 * i] * 1e6
                                 << std::setw(25) << all_stats_[3 * i + 1] * 1e6 << '\n';
                }
                std::cout << per_rank.str() << std::endl;

                std::ostringstream global;
                global << std::left << std::setw(25) << "Global messages count" << std::setw(25) << "Avg Latency (μs)"
                       << std::setw(25) << "Min Latency (μs)" << std::setw(25) << "Max Latency (μs)" << std::setw(25)
                       << "Iterations" << '\n'
                       << std::setw(25) << adapter_.message_count() << std::setw(25) << global_stats_.avg * 1e6
                       << std::setw(25) << global_stats_.min * 1e6 << std::setw(25) << global_stats_.max * 1e6
                       << std::setw(25) << iterations_ << '\n';
                std::cout << global.str() << std::endl;
                // @formatter:on
        }

        void write_csv(const std::string &filename, const std::vector<double> &all_timestamps, int per_rank) const
        {
                std::ofstream out_file(filename, std::ios::out | std::ios::trunc);
                if (!out_file) {
                        throw std::runtime_error("Unable to open file " + filename + " for writing");
                }

                out_file << "Rank,Iteration,Starttime,Endtime\n";

                std::string buffer;
                buffer.reserve(1U << 20);

                char number[128];
                const auto append_integer = [&](long long value) {
                        const auto [ptr, ec] = std::to_chars(number, number + sizeof(number), value);
                        if (ec != std::errc{}) {
                                throw std::runtime_error("Failed to format integer while writing " + filename);
                        }
                        buffer.append(number, ptr);
                };
                const auto append_double = [&](double value) {
                        const auto [ptr, ec] =
                            std::to_chars(number, number + sizeof(number), value, std::chars_format::fixed, 8);
                        if (ec != std::errc{}) {
                                throw std::runtime_error("Failed to format timestamp while writing " + filename);
                        }
                        buffer.append(number, ptr);
                };
                const auto flush_buffer = [&]() {
                        out_file.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                        buffer.clear();
                };

                for (int r = 0; r < csize_; ++r) {
                        const std::size_t rank_offset =
                            static_cast<std::size_t>(r) * static_cast<std::size_t>(per_rank);
                        for (std::size_t i = 0; i < iterations_; ++i) {
                                const std::size_t offset = rank_offset + 2 * i;
                                append_integer(r);
                                buffer.push_back(',');
                                append_integer(static_cast<long long>(i));
                                buffer.push_back(',');
                                append_double(all_timestamps[offset]);
                                buffer.push_back(',');
                                append_double(all_timestamps[offset + 1]);
                                buffer.push_back('\n');

                                if (buffer.size() >= (1U << 20)) {
                                        flush_buffer();
                                }
                        }
                }
                if (!buffer.empty()) {
                        flush_buffer();
                }

                out_file.flush();
                if (!out_file) {
                        throw std::runtime_error("Failed while writing " + filename);
                }
        }

        Adapter &adapter_;
        Options options_;
        int rank_;
        int csize_;
        std::size_t max_iterations_;
        std::size_t iterations_ = 0;
        std::vector<double> timestamps_;
        LocalStats local_stats_{};
        LocalStats global_stats_{};
        std::vector<double> all_stats_;
};

} // namespace benchmark
