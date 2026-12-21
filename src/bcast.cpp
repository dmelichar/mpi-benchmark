#include <algorithm>
#include <cstddef>
#include <vector>

#include <mpi.h>

#include "core/benchmark.hpp"

template <typename T> class BcastAdapter {
      public:
        BcastAdapter(int message_size, int rank, int csize)
            : message_size_(message_size), datatype_(benchmark::mpi_datatype<T>())
        {
                buffer_.resize(std::max<std::size_t>(1, static_cast<std::size_t>(message_size_)));
                if (rank == 0) {
                        std::fill(buffer_.begin(), buffer_.end(), static_cast<T>(0));
                }
                (void)csize;
                buffer_data_ = buffer_.data();
        }

        void invoke() { MPI_Bcast(buffer_data_, message_size_, datatype_, 0, MPI_COMM_WORLD); }

        int message_count() const { return message_size_; }

      private:
        int message_size_;
        MPI_Datatype datatype_;
        std::vector<T> buffer_;
        T *buffer_data_ = nullptr;
};

int main(int argc, char *argv[])
{
        MPI_Init(&argc, &argv);
        const int status = benchmark::run_bcast<BcastAdapter>(
            argc, argv, {"bcast", "Specify file with broadcast message length in elements"});
        MPI_Finalize();
        return status;
}
