#pragma once

#include <charconv>
#include <cmath>
#include <getopt.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace benchmark {

struct BenchmarkSpec {
        std::string name;
        std::string input_description;
};

struct Options {
        std::string messages = "default_messages.txt";
        std::string output = "default_output.txt";
        double timeout = 10.0;
        std::string dtype = "double";
        bool verbose = false;
        bool help = false;
};

class CliError : public std::runtime_error {
      public:
        using std::runtime_error::runtime_error;
};

inline bool is_supported_dtype(std::string_view dtype)
{
        return dtype == "char" || dtype == "int" || dtype == "double";
}

inline void print_help(const BenchmarkSpec &spec, std::ostream &os)
{
        // @formatter:off
        os << "Help: This program runs a MPI " << spec.name << "\n"
           << "Options:\n"
           << "  -h, --help            Show this help message\n"
           << "  -m, --fmessages FILE  " << spec.input_description << " (default: default_messages.txt)\n"
           << "  -o, --foutput FILE    Specify output file (default: default_output.txt)\n"
           << "  -t, --timeout NUM     Specify timeout value in seconds (default: 10)\n"
           << "  -d, --dtype TYPE      Specify char for MPI_CHAR, double for MPI_DOUBLE "
              "or int for MPI_INT (default: double)\n"
           << "  -v, --verbose         Enable verbose mode\n";
        // @formatter:on
}

inline double parse_timeout(const char *text)
{
        std::string_view value(text);
        double seconds = 0.0;
        const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), seconds);
        if (ec != std::errc{} || ptr != value.data() + value.size() || !std::isfinite(seconds) || seconds <= 0.0) {
                throw CliError(std::string("Invalid timeout value: ") + text);
        }
        return seconds;
}

inline Options parse_options(int argc, char *argv[], const BenchmarkSpec &spec)
{
        (void)spec;

        Options options;
        const option long_options[] = {{"help", no_argument, nullptr, 'h'},
                                       {"fmessages", required_argument, nullptr, 'm'},
                                       {"foutput", required_argument, nullptr, 'o'},
                                       {"timeout", required_argument, nullptr, 't'},
                                       {"dtype", required_argument, nullptr, 'd'},
                                       {"verbose", no_argument, nullptr, 'v'},
                                       {nullptr, 0, nullptr, 0}};

        opterr = 0;
        optind = 1;

        int opt = 0;
        while ((opt = getopt_long(argc, argv, "hm:o:t:d:v", long_options, nullptr)) != -1) {
                switch (opt) {
                case 'h':
                        options.help = true;
                        return options;
                case 'm':
                        options.messages = optarg;
                        break;
                case 'o':
                        options.output = optarg;
                        break;
                case 't':
                        options.timeout = parse_timeout(optarg);
                        break;
                case 'd':
                        options.dtype = optarg;
                        break;
                case 'v':
                        options.verbose = true;
                        break;
                case '?':
                default: {
                        std::string unknown = optopt != 0 ? std::string(1, static_cast<char>(optopt)) : std::string();
                        if (optind > 0 && optind <= argc) {
                                unknown = argv[optind - 1];
                        }
                        throw CliError("Unknown option: " + unknown);
                }
                }
        }

        if (optind < argc) {
                throw CliError("Unexpected argument: " + std::string(argv[optind]));
        }
        if (!is_supported_dtype(options.dtype)) {
                throw CliError("Unknown dtype option: " + options.dtype);
        }
        return options;
}

} // namespace benchmark
