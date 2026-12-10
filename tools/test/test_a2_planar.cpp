#if defined(NAM_ENABLE_A2_FAST)

  #include <cassert>
  #include <cmath>
  #include <cstring>
  #include <iostream>
  #include <memory>
  #include <vector>

  #include "NAM/dsp.h"
  #include "NAM/wavenet/a2_fast.h"
  #include "NAM/wavenet/a2_planar.h"

namespace test_a2_planar
{

  #if defined(NAM_A2_PLANAR)

namespace
{

using test_a2_fast::a2_weight_count;
using test_a2_fast::build_a2_config;
using test_a2_fast::make_deterministic_weights;
using test_a2_fast::make_test_input;
using test_a2_fast::run_dsp;

void assert_bit_identical(const std::vector<NAM_SAMPLE>& reference, const std::vector<NAM_SAMPLE>& planar, int channels,
                          int block_size)
{
  assert(reference.size() == planar.size());
  if (std::memcmp(reference.data(), planar.data(), reference.size() * sizeof(NAM_SAMPLE)) == 0)
    return;

  size_t first = 0;
  while (first < reference.size() && reference[first] == planar[first])
    first++;
  std::cerr << "A2 planar kernel (channels=" << channels << ", block=" << block_size
            << ") is not bit-identical to the reference: first difference at sample " << first
            << " (reference=" << reference[first] << ", planar=" << planar[first] << ")" << std::endl;
  assert(false);
}

void check_channels(int channels)
{
  const auto config = build_a2_config(channels);
  int detected = 0;
  assert(nam::wavenet::a2_fast::is_a2_shape(config, &detected));
  assert(detected == channels);

  const auto weights = make_deterministic_weights(a2_weight_count(channels), 0xA2u + channels);
  const auto input_wrapping_every_ring = make_test_input(20000, 48000.0);

  constexpr int kBlockSizesAroundVectorAndTileWidths[] = {1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 65, 128, 512};
  for (const int block_size : kBlockSizesAroundVectorAndTileWidths)
  {
    auto reference = nam::wavenet::a2_fast::create_a2_fast_reference_model(channels, weights, 48000.0);
    auto planar = nam::wavenet::a2_fast::create_a2_planar_model(channels, weights, 48000.0);
    assert(planar != nullptr);
    assert(reference->GetPrewarmSamples() == planar->GetPrewarmSamples());

    const auto out_reference = run_dsp(*reference, input_wrapping_every_ring, block_size);
    const auto out_planar = run_dsp(*planar, input_wrapping_every_ring, block_size);
    assert_bit_identical(out_reference, out_planar, channels, block_size);
  }
}

} // namespace

void test_bit_identical_nano()
{
  check_channels(3);
}

void test_bit_identical_standard()
{
  check_channels(8);
}

void test_factory_selects_planar()
{
  for (const int channels : {3, 8})
  {
    const auto config = build_a2_config(channels);
    const auto weights = make_deterministic_weights(a2_weight_count(channels), 0x5Eu + channels);
    auto model_config = nam::wavenet::a2_fast::create_a2_fast_config(config, 48000.0);
    auto from_factory = model_config->create(weights, 48000.0);
    auto planar = nam::wavenet::a2_fast::create_a2_planar_model(channels, weights, 48000.0);

    const auto input = make_test_input(4096, 48000.0);
    const auto out_factory = run_dsp(*from_factory, input, 64);
    const auto out_planar = run_dsp(*planar, input, 64);
    assert(std::memcmp(out_factory.data(), out_planar.data(), out_factory.size() * sizeof(NAM_SAMPLE)) == 0);
  }
}

  #else // NAM_A2_PLANAR

void test_bit_identical_nano() {}
void test_bit_identical_standard() {}
void test_factory_selects_planar() {}

  #endif // NAM_A2_PLANAR

} // namespace test_a2_planar

#endif // NAM_ENABLE_A2_FAST
