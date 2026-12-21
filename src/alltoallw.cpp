#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <mpi.h>

#include "core/benchmark.hpp"

namespace {

template <typename T> void compute_byte_displacements(const std::vector<int> &counts, std::vector<int> &displacements)
{
        long long offset = 0;
        for (std::size_t i = 0; i < counts.size(); ++i) {
                if (offset > std::numeric_limits<int>::max()) {
                        throw std::runtime_error("Alltoallw displacement exceeds MPI int range");
                }
                displacements[i] = static_cast<int>(offset);
                offset += static_cast<long long>(counts[i]) * static_cast<long long>(sizeof(T));
        }
        if (offset > std::numeric_limits<int>::max()) {
                throw std::runtime_error("Alltoallw buffer size exceeds MPI int range");
        }
}

} // namespace

template <typename T> class AlltoallwAdapter {
      public:
        AlltoallwAdapter(const benchmark::M2mDistribution &distribution, int rank, int csize)
            : distribution_(distribution), datatype_(benchmark::mpi_datatype<T>())
        {
                sendcounts_.resize(static_cast<std::size_t>(csize));
                recvcounts_.resize(static_cast<std::size_t>(csize));
                for (int peer = 0; peer < csize; ++peer) {
                        sendcounts_[static_cast<std::size_t>(peer)] = distribution_.at(rank, peer);
                        recvcounts_[static_cast<std::size_t>(peer)] = distribution_.at(peer, rank);
                }

                senddispls_.resize(static_cast<std::size_t>(csize));
                recvdispls_.resize(static_cast<std::size_t>(csize));
                compute_byte_displacements<T>(sendcounts_, senddispls_);
                compute_byte_displacements<T>(recvcounts_, recvdispls_);

                const int send_elements = std::accumulate(sendcounts_.begin(), sendcounts_.end(), 0);
                const int recv_elements = std::accumulate(recvcounts_.begin(), recvcounts_.end(), 0);
                sbuffer_.resize(std::max<std::size_t>(1, static_cast<std::size_t>(send_elements)));
                rbuffer_.resize(std::max<std::size_t>(1, static_cast<std::size_t>(recv_elements)));
                std::fill(sbuffer_.begin(), sbuffer_.end(), static_cast<T>(rank));

                sendtypes_.assign(static_cast<std::size_t>(csize), datatype_);
                recvtypes_.assign(static_cast<std::size_t>(csize), datatype_);

                send_total_ = send_elements;
                sbuffer_data_ = sbuffer_.data();
                rbuffer_data_ = rbuffer_.data();
                sendcounts_data_ = sendcounts_.data();
                recvcounts_data_ = recvcounts_.data();
                senddispls_data_ = senddispls_.data();
                recvdispls_data_ = recvdispls_.data();
                sendtypes_data_ = sendtypes_.data();
                recvtypes_data_ = recvtypes_.data();
        }

        void invoke()
        {
                MPI_Alltoallw(sbuffer_data_,
                              sendcounts_data_,
                              senddispls_data_,
                              sendtypes_data_,
                              rbuffer_data_,
                              recvcounts_data_,
                              recvdispls_data_,
                              recvtypes_data_,
                              MPI_COMM_WORLD);
        }

        int message_count() const { return send_total_; }

      private:
        const benchmark::M2mDistribution &distribution_;
        MPI_Datatype datatype_;
        std::vector<int> sendcounts_;
        std::vector<int> recvcounts_;
        std::vector<int> senddispls_;
        std::vector<int> recvdispls_;
        std::vector<MPI_Datatype> sendtypes_;
        std::vector<MPI_Datatype> recvtypes_;
        std::vector<T> sbuffer_;
        std::vector<T> rbuffer_;
        int send_total_ = 0;
        T *sbuffer_data_ = nullptr;
        T *rbuffer_data_ = nullptr;
        const int *sendcounts_data_ = nullptr;
        const int *recvcounts_data_ = nullptr;
        const int *senddispls_data_ = nullptr;
        const int *recvdispls_data_ = nullptr;
        const MPI_Datatype *sendtypes_data_ = nullptr;
        const MPI_Datatype *recvtypes_data_ = nullptr;
};

int main(int argc, char *argv[])
{
        MPI_Init(&argc, &argv);
        const int status = benchmark::run_m2m<AlltoallwAdapter>(
            argc, argv, {"alltoallw", "Specify file with m2m messages (nproc rows of nproc counts)"});
        MPI_Finalize();
        return status;
}
