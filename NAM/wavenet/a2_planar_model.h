#pragma once

#include "a2_planar.h"

#if defined(NAM_A2_PLANAR)

  #include <algorithm>
  #include <array>
  #include <cstring>
  #include <iterator>
  #include <sstream>
  #include <stdexcept>
  #include <vector>

  #include "a2_fast.h"

namespace nam
{
namespace wavenet
{
namespace a2_fast
{

// -----------------------------------------------------------------------------
// Weights
//
// Parsed in exactly A2FastModel::_load_weights' order -- which is the generic
// WaveNet's order -- into exactly its layout, so the two engines are fed
// identical numbers and only the kernel differs.
// -----------------------------------------------------------------------------
template <int C>
struct PlanarLayerWeights
{
  int kernel_size = 0;
  int dilation = 0;
  int max_lookback = 0; // (kernel_size - 1) * dilation

  /// kernel_size * C * C floats. Tap k, output i, input j lives at [k*C*C + j*C + i].
  std::vector<float> conv_w;
  std::array<float, C> conv_b{};
  /// Input mixin (condition size 1 -> C), no bias.
  std::array<float, C> mixin_w{};
  /// layer1x1 (C -> C), column-major: [j*C + i] is bottleneck j to output i.
  std::array<float, C * C> l1x1_w{};
  std::array<float, C> l1x1_b{};
};

template <int C>
struct PlanarWeights
{
  /// Rechannel (input size 1 -> C), no bias.
  std::array<float, C> rechannel_w{};
  std::array<PlanarLayerWeights<C>, kNumLayers> layers;
  /// Head rechannel (C -> 1), kernel 16. At tap k the matrix is 1 x C.
  std::array<std::array<float, C>, kHeadKernelSize> head_w{};
  float head_b = 0.0f;
  /// The trailing float of the stream, which overrides the JSON head_scale.
  float head_scale = 1.0f;
};

template <int C>
PlanarWeights<C> parse_weights(const std::vector<float>& weights)
{
  PlanarWeights<C> out;

  auto it = weights.begin();
  const auto end = weights.end();
  auto take = [&]() -> float {
    if (it == end)
      throw std::runtime_error("A2PlanarModel: weight stream exhausted");
    return *it++;
  };

  for (int i = 0; i < C; i++)
    out.rechannel_w[i] = take();

  for (int li = 0; li < kNumLayers; li++)
  {
    PlanarLayerWeights<C>& L = out.layers[li];
    L.kernel_size = kKernelSizes[li];
    L.dilation = kDilations[li];
    L.max_lookback = (L.kernel_size - 1) * L.dilation;
    const int K = L.kernel_size;

    // Conv1D read order: for i in out, for j in in, for k in taps.
    L.conv_w.assign(static_cast<size_t>(K) * C * C, 0.0f);
    for (int i = 0; i < C; i++)
      for (int j = 0; j < C; j++)
        for (int k = 0; k < K; k++)
          L.conv_w[static_cast<size_t>(k) * C * C + static_cast<size_t>(j) * C + i] = take();
    for (int i = 0; i < C; i++)
      L.conv_b[i] = take();

    for (int i = 0; i < C; i++)
      L.mixin_w[i] = take();

    // Conv1x1 read order: for i in out, for j in in.
    for (int i = 0; i < C; i++)
      for (int j = 0; j < C; j++)
        L.l1x1_w[static_cast<size_t>(j) * C + i] = take();
    for (int i = 0; i < C; i++)
      L.l1x1_b[i] = take();
  }

  for (int j = 0; j < C; j++)
    for (int k = 0; k < kHeadKernelSize; k++)
      out.head_w[k][j] = take();
  out.head_b = take();
  out.head_scale = take();

  if (it != end)
  {
    std::stringstream ss;
    ss << "A2PlanarModel: weight stream has " << std::distance(it, end) << " trailing values";
    throw std::runtime_error(ss.str());
  }

  return out;
}

/// Receptive field, counted exactly as A2FastModel counts it, so the planar
/// models warm up over the same number of samples as the code they replace.
inline int planar_prewarm_samples()
{
  int prewarm = 1;
  for (int li = 0; li < kNumLayers; li++)
    prewarm += (kKernelSizes[li] - 1) * kDilations[li];
  prewarm += kHeadKernelSize - 1;
  return prewarm;
}

// -----------------------------------------------------------------------------
// Planar history ring: C channel planes side by side, one linear buffer each,
// written forward and memmoved back when it runs out.
//
// This is a2_fast's NAM_A2_RING_MODE=0 strategy, in planar layout. Four
// strategies were measured -- power-of-two with an eagerly mirrored tail
// (a2_fast's shipped default), power-of-two with a lazy mirror, exactly-sized
// with a lazy mirror, and this one -- and linear+rewind won for both channel
// counts once the residual writes go straight into the next layer's ring. It
// has no mirror to maintain, no masking on reads, and every read is contiguous;
// it pays instead with an occasional large memmove, amortised over many blocks
// by the 2*lookback sizing.
//
// ARMv7 re-ran that sweep and agrees at C=3, emphatically: linear+rewind is
// 1.378x against a2_fast where the eager mirror is 1.322x, the largest single
// gain available after the tile width. On a 32 KB L1D the mirror's per-block
// memcpy across all 23 layers is not merely overhead, it is eviction.
//
// At C=8 the same sweep put the lazy mirror marginally ahead -- 1.312x against
// linear's 1.309x -- and that difference is kept out of this file deliberately.
// It is 0.2%, against a run-to-run spread of 0.5% on the same board, so it is
// below what the measurement can resolve; carrying a second ring implementation
// into shipped code to chase it would be buying complexity with noise.
// -----------------------------------------------------------------------------
template <int C, int WritableColumnsPastEnd = 0>
struct PlanarRing
{
  std::vector<float> data;
  int cap = 0; ///< columns per plane
  int stride = 0; ///< distance between channel planes
  int wpos = 0;
  int lookback = 0;

  void reset(int max_lookback, int max_buffer)
  {
    lookback = max_lookback;
    cap = 2 * max_lookback + max_buffer;
    stride = cap + WritableColumnsPastEnd;
    data.assign(static_cast<size_t>(C) * stride, 0.0f);
    wpos = max_lookback;
  }

  float* plane(int c) { return data.data() + static_cast<size_t>(c) * stride; }
  const float* plane(int c) const { return data.data() + static_cast<size_t>(c) * stride; }

  /// Make room for an n-frame write, rewinding if it would not fit.
  void prepare(int n)
  {
    if (wpos + n > cap)
    {
      for (int c = 0; c < C; c++)
        std::memmove(plane(c), plane(c) + (wpos - lookback), static_cast<size_t>(lookback) * sizeof(float));
      wpos = lookback;
    }
  }

  /// Where an n-frame block is written. Always one contiguous run.
  float* write_ptr(int c) { return plane(c) + wpos; }

  void commit(int n) { wpos += n; }

  /// First column of an n-frame read looking `lookback_frames` further back than
  /// the block just written.
  int tap(int lookback_frames, int n) const { return wpos - n - lookback_frames; }
};

template <int C, int WritableColumnsPastEnd, typename Cache>
void CacheRingState(const PlanarRing<C, WritableColumnsPastEnd>& ring, Cache& cache)
{
  const int last_column = ring.wpos - 1;
  for (int c = 0; c < C; c++)
    cache[c] = ring.plane(c)[last_column];
}

template <int C, int WritableColumnsPastEnd, typename Cache>
void RestoreRingFromCache(PlanarRing<C, WritableColumnsPastEnd>& ring, const Cache& cache)
{
  for (int c = 0; c < C; c++)
  {
    float* p = ring.plane(c);
    std::fill(p, p + ring.cap, cache[c]);
  }
  ring.wpos = ring.lookback;
}

/// Mirrors A2FastModel::prewarm: a2_fast.cpp is upstream's, and the fork's edits there stay at the planar dispatch.
template <int Channels, int WritableColumnsPastEnd = 0>
class A2PlanarModel : public DSP
{
public:
  explicit A2PlanarModel(double expected_sample_rate)
  : DSP(/*in_channels=*/1, /*out_channels=*/1, expected_sample_rate)
  , _prewarm_samples(planar_prewarm_samples())
  {
  }

  int GetPrewarmSamples() override { return _prewarm_samples; }

  using DSP::prewarm;
  void prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput = nullptr) override
  {
    if (GetMaxBufferSize() == 0)
      SetMaxBufferSize(NAM_DEFAULT_MAX_BUFFER_SIZE);

    const NAM_SAMPLE input = constantInput == nullptr ? 0.0 : constantInput[0];
    if (_has_cached_prewarm_state && input == _cached_prewarm_input)
      PrewarmFromCache();
    else
    {
      DSP::prewarm(&input, &_cached_prewarm_output);
      CacheStateAsPrewarmed();
      _has_cached_prewarm_state = true;
      _cached_prewarm_input = input;
    }

    if (constantOutput != nullptr)
      constantOutput[0] = _cached_prewarm_output;
  }

  bool ConstantInputGivesConstantOutput() const override { return true; }

protected:
  static constexpr int C = Channels;
  using Ring = PlanarRing<C, WritableColumnsPastEnd>;

  std::array<Ring, kNumLayers> _rings;
  Ring _head_ring;

private:
  void PrewarmFromCache()
  {
    for (int li = 0; li < kNumLayers; li++)
      RestoreRingFromCache(_rings[li], _cached_layer_state[li]);
    RestoreRingFromCache(_head_ring, _cached_head_state);
  }

  void CacheStateAsPrewarmed()
  {
    for (int li = 0; li < kNumLayers; li++)
      CacheRingState(_rings[li], _cached_layer_state[li]);
    CacheRingState(_head_ring, _cached_head_state);
  }

  int _prewarm_samples = 0;
  std::array<std::array<float, C>, kNumLayers> _cached_layer_state{};
  std::array<float, C> _cached_head_state{};
  bool _has_cached_prewarm_state = false;
  NAM_SAMPLE _cached_prewarm_input = 0.0;
  NAM_SAMPLE _cached_prewarm_output = 0.0;
};

} // namespace a2_fast
} // namespace wavenet
} // namespace nam

#endif // NAM_A2_PLANAR
