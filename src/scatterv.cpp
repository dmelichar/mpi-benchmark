#include <algorithm>
#include <cstddef>
#include <vector>

#include <mpi.h>

#include "core/benchmark.hpp"

template <typename T> class ScattervAdapter {
      public:
        ScattervAdapter(const benchmark::Distribution &distribution, int rank, int csize)
            : distribution_(distribution), rank_(rank), csize_(csize), datatype_(benchmark::mpi_datatype<T>())
        {
                const std::size_t send_size =
                    rank_ == 0 ? std::max<std::size_t>(1, static_cast<std::size_t>(distribution_.total)) : 1;
                sbuffer_.resize(send_size);

                if (rank_ == 0) {
                        std::size_t offset = 0;
                        for (int i = 0; i < csize_; ++i) {
                                const int count = distribution_.counts[static_cast<std::size_t>(i)];
                                std::fill_n(sbuffer_.begin() + static_cast<std::ptrdiff_t>(offset),
                                            count,
                                            static_cast<T>(i + 1));
                                offset += static_cast<std::size_t>(count);
                        }
                }

                const int receive_count = distribution_.counts[static_cast<std::size_t>(rank_)];
                rbuffer_.resize(std::max<std::size_t>(1, static_cast<std::size_t>(receive_count)));

                sendcounts_ = distribution_.counts.data();
                displs_ = distribution_.displs.data();
                sbuffer_data_ = sbuffer_.data();
                rbuffer_data_ = rbuffer_.data();
                recvcount_ = receive_count;
        }

        void invoke()
        {
                MPI_Scatterv(sbuffer_data_,
                             sendcounts_,
                             displs_,
                             datatype_,
                             rbuffer_data_,
                             recvcount_,
                             datatype_,
                             0,
                             MPI_COMM_WORLD);
        }

        int message_count() const { return distribution_.total; }

      private:
        const benchmark::Distribution &distribution_;
        int rank_;
        int csize_;
        MPI_Datatype datatype_;
        std::vector<T> sbuffer_;
        std::vector<T> rbuffer_;
        const int *sendcounts_ = nullptr;
        const int *displs_ = nullptr;
        T *sbuffer_data_ = nullptr;
        T *rbuffer_data_ = nullptr;
        int recvcount_ = 0;
};

int main(int argc, char *argv[])
{
        MPI_Init(&argc, &argv);
        const int status = benchmark::run_distribution<ScattervAdapter>(
            argc, argv, {"scatterv", "Specify file with messages (one row of nproc counts)"});
        MPI_Finalize();
        return status;
}
