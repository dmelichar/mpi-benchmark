#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>

namespace benchmark {

struct LocalStats {
        double min = 0.0;
        double max = 0.0;
        double avg = 0.0;
};

inline LocalStats compute_local_stats(const double *timestamps, std::size_t iterations)
{
        if (iterations == 0) {
                return {};
        }

        double min = std::numeric_limits<double>::infinity();
        double max = -std::numeric_limits<double>::infinity();
        double sum = 0.0;

        for (std::size_t i = 0; i < iterations; ++i) {
                const double latency = timestamps[2 * i + 1] - timestamps[2 * i];
                min = std::min(min, latency);
                max = std::max(max, latency);
                sum += latency;
        }

        return {min, max, sum / static_cast<double>(iterations)};
}

} // namespace benchmark
