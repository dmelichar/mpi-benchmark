#include <algorithm>
#include <cstddef>
#include <vector>

#include <mpi.h>

#include "core/benchmark.hpp"

template <typename T> class GathervAdapter {
      public:
        GathervAdapter(const benchmark::Distribution &distribution, int rank, int csize)
            : distribution_(distribution), rank_(rank), datatype_(benchmark::mpi_datatype<T>())
        {
                const int sendcount = distribution_.counts[static_cast<std::size_t>(rank_)];
                sbuffer_.resize(std::max<std::size_t>(1, static_cast<std::size_t>(sendcount)));
                std::fill_n(sbuffer_.begin(), sendcount, static_cast<T>(rank_));

                const std::size_t receive_size =
                    rank_ == 0 ? std::max<std::size_t>(1, static_cast<std::size_t>(distribution_.total)) : 1;
                rbuffer_.resize(receive_size);

                (void)csize;
                sendcount_ = sendcount;
                sbuffer_data_ = sbuffer_.data();
                rbuffer_data_ = rbuffer_.data();
                sendcounts_ = distribution_.counts.data();
                displs_ = distribution_.displs.data();
        }

        void invoke()
        {
                MPI_Gatherv(sbuffer_data_,
                            sendcount_,
                            datatype_,
                            rbuffer_data_,
                            sendcounts_,
                            displs_,
                            datatype_,
                            0,
                            MPI_COMM_WORLD);
        }

        int message_count() const { return distribution_.total; }

      private:
        const benchmark::Distribution &distribution_;
        int rank_;
        MPI_Datatype datatype_;
        std::vector<T> sbuffer_;
        std::vector<T> rbuffer_;
        T *sbuffer_data_ = nullptr;
        T *rbuffer_data_ = nullptr;
        const int *sendcounts_ = nullptr;
        const int *displs_ = nullptr;
        int sendcount_ = 0;
};

int main(int argc, char *argv[])
{
        MPI_Init(&argc, &argv);
        const int status = benchmark::run_distribution<GathervAdapter>(
            argc, argv, {"gatherv", "Specify file with messages (one row of nproc counts)"});
        MPI_Finalize();
        return status;
}
