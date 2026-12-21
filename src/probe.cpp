#include <mpi.h>

#include "core/benchmark.hpp"

template <typename T> class EmptyAdapter {
      public:
        EmptyAdapter(int, int, int) {}
        void invoke() noexcept {}
        int message_count() const { return 0; }
};

int main(int argc, char *argv[])
{
        MPI_Init(&argc, &argv);
        const int status = benchmark::run_probe<EmptyAdapter>(
            argc, argv, {"harness_probe", "Specify file with messages (ignored by the probe)"});
        MPI_Finalize();
        return status;
}
