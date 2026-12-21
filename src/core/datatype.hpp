#pragma once

#include <mpi.h>

namespace benchmark {

template <typename T> struct MpiDatatype;

template <> struct MpiDatatype<char> {
        static MPI_Datatype value() { return MPI_CHAR; }
};

template <> struct MpiDatatype<int> {
        static MPI_Datatype value() { return MPI_INT; }
};

template <> struct MpiDatatype<double> {
        static MPI_Datatype value() { return MPI_DOUBLE; }
};

template <typename T> MPI_Datatype mpi_datatype() { return MpiDatatype<T>::value(); }

} // namespace benchmark
