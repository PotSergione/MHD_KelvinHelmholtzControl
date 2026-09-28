#pragma once

#include <bout/boutcomm.hxx>
#include <bout/bout_types.hxx>

#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>

namespace bout_control {

inline int rank() { return BoutComm::rank(); }

inline void barrier() { MPI_Barrier(BoutComm::get()); }

inline void broadcast(BoutReal& value) {
  MPI_Bcast(&value, sizeof(BoutReal), MPI_BYTE, 0, BoutComm::get());
}

inline bool read_action(BoutReal& value) {
  bool success = true;
  if (rank() == 0) {
    success = static_cast<bool>(std::cin >> value);
  }
  int ok = success ? 1 : 0;
  MPI_Bcast(&ok, 1, MPI_INT, 0, BoutComm::get());
  success = ok == 1;
  if (success) {
    broadcast(value);
  }
  return success;
}

inline void announce_ready(int step, BoutReal time) {
  if (rank() == 0) {
    std::cout << "BOUT_CONTROL_READY step=" << step << " time=" << time << '\n'
              << std::flush;
  }
}

template <typename Container>
void write_binary_atomic(const std::string& filename, const Container& values) {
  const std::string temporary = filename + ".tmp";
  std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
  if (!values.empty()) {
    stream.write(reinterpret_cast<const char*>(&values[0]),
                 static_cast<std::streamsize>(values.size() * sizeof(values[0])));
  }
  stream.close();
  if (!stream) {
    throw std::runtime_error("Failed to write control observation: " + temporary);
  }
  if (std::rename(temporary.c_str(), filename.c_str()) != 0) {
    throw std::runtime_error("Failed to publish control observation: " + filename);
  }
}

} // namespace bout_control
