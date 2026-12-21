#include <cstdlib>
#include <exception>
#include <iostream>

#include <mpi.h>

#include "core/entry.hpp"

// Negative test helper: deliberately report different local iteration counts on
// rank 0 and rank 1 so ensure_equal_iterations() must fail without hanging.
int main(int argc, char *argv[])
{
        MPI_Init(&argc, &argv);

        int rank = 0;
        int csize = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &csize);

        try {
                const unsigned long long local_iterations = rank == 0 ? 5ULL : 6ULL;
                benchmark::ensure_equal_iterations(static_cast<std::size_t>(local_iterations), csize);
        } catch (const std::exception &e) {
                if (rank == 0) {
                        std::cerr << "ERROR: " << e.what() << std::endl;
                }
                benchmark::abort_job();
        }

        MPI_Finalize();
        return EXIT_SUCCESS;
}
