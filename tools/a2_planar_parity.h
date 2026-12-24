#pragma once

#include "NAM/wavenet/a2_planar.h"

#if defined(NAM_A2_PLANAR)

  #include <cmath>
  #include <cstring>
  #include <sstream>
  #include <string>
  #include <vector>

  #include "NAM/dsp.h"

struct PlanarParity
{
  bool holds;
  std::string description;
};

inline PlanarParity planar_parity(const std::vector<NAM_SAMPLE>& reference, const std::vector<NAM_SAMPLE>& planar)
{
  std::ostringstream description;
  if (reference.size() != planar.size())
    return {false, "a different length"};
  if (std::memcmp(reference.data(), planar.data(), reference.size() * sizeof(NAM_SAMPLE)) == 0)
    return {true, "bit-identical"};

  #if defined(NAM_A2_PLANAR_AVX2)
  // The generic WaveNet, too, is only 111 dB from a2_fast on the tests' random weights.
  constexpr double kRoundingOnlyDb = 110.0;
  double signal = 0.0;
  double difference = 0.0;
  for (size_t i = 0; i < reference.size(); i++)
  {
    signal += std::pow(static_cast<double>(reference[i]), 2.0);
    difference += std::pow(static_cast<double>(planar[i]) - reference[i], 2.0);
  }
  const double below_signal_db = 10.0 * std::log10(signal / difference);
  description << "the difference is " << below_signal_db << " dB below the signal";
  return {below_signal_db >= kRoundingOnlyDb, description.str()};
  #else
  size_t first = 0;
  while (first < reference.size() && reference[first] == planar[first])
    first++;
  description << "first difference at sample " << first;
  return {false, description.str()};
  #endif
}

#endif // NAM_A2_PLANAR
