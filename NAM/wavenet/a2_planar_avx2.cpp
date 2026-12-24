#include "a2_planar_model.h"

#if defined(NAM_A2_PLANAR_AVX2)

  #include <immintrin.h>

  #include <array>
  #include <memory>
  #include <vector>

  // GCC keeps the accumulators in registers only once the loops over them are unrolled.
  #define NAM_A2_AVX2_UNROLL _Pragma("GCC unroll 15")

namespace nam
{
namespace wavenet
{
namespace a2_fast
{

namespace
{

constexpr int kLanes = 8;
constexpr int kPaddingToWholeVector = kLanes - 1;

inline __m256 fma(__m256 sum, __m256 x, const float& weight)
{
  return _mm256_fmadd_ps(x, _mm256_broadcast_ss(&weight), sum);
}

inline __m256 leaky_relu(__m256 x)
{
  return _mm256_max_ps(x, _mm256_mul_ps(x, _mm256_set1_ps(kLeakySlope)));
}

template <int Channels>
class A2PlanarAvx2 : public A2PlanarModel<Channels, kPaddingToWholeVector>
{
  using Base = A2PlanarModel<Channels, kPaddingToWholeVector>;
  using typename Base::Ring;
  using Base::_head_ring;
  using Base::_rings;
  using Base::C;

  /// The most accumulators, one per channel and vector, that fit AVX2's 16 registers.
  static constexpr int kTileVectors = C == 3 ? 4 : 1;

  using Planes = std::array<float*, C>;
  using Taps = std::array<std::array<const float*, C>, kHeadKernelSize>;

public:
  A2PlanarAvx2(const std::vector<float>& weights, double expected_sample_rate)
  : Base(expected_sample_rate)
  , _w(parse_weights<C>(weights))
  {
  }

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames) override
  {
    if (num_frames > this->GetMaxBufferSize())
      SetMaxBufferSize(num_frames);

    const Planes first = begin_write(_rings[0], num_frames);
    for (int f = 0; f < num_frames; f++)
    {
      const float x = static_cast<float>(input[0][f]);
      _condition[f] = x;
      for (int c = 0; c < C; c++)
        first[c][f] = _w.rechannel_w[c] * x;
    }
    _rings[0].commit(num_frames);

    const Planes head = begin_write(_head_ring, num_frames);
    layer<true, true>(0, num_frames, head, begin_write(_rings[1], num_frames));
    for (int li = 1; li < kNumLayers - 1; li++)
    {
      _rings[li].commit(num_frames);
      layer<false, true>(li, num_frames, head, begin_write(_rings[li + 1], num_frames));
    }
    _rings[kNumLayers - 1].commit(num_frames);
    layer<false, false>(kNumLayers - 1, num_frames, head, {});
    _head_ring.commit(num_frames);

    head_rechannel(num_frames);
    for (int f = 0; f < num_frames; f++)
      output[0][f] = static_cast<NAM_SAMPLE>(_output[f]);
  }

protected:
  void SetMaxBufferSize(const int maxBufferSize) override
  {
    DSP::SetMaxBufferSize(maxBufferSize);
    _condition.assign(maxBufferSize + kPaddingToWholeVector, 0.0f);
    _output.assign(maxBufferSize + kPaddingToWholeVector, 0.0f);
    for (int li = 0; li < kNumLayers; li++)
      _rings[li].reset(_w.layers[li].max_lookback, maxBufferSize);
    _head_ring.reset(kHeadKernelSize - 1, maxBufferSize);
  }

private:
  static Planes begin_write(Ring& ring, int num_frames)
  {
    ring.prepare(num_frames);
    Planes planes;
    for (int c = 0; c < C; c++)
      planes[c] = ring.write_ptr(c);
    return planes;
  }

  static Taps tap_planes(const Ring& ring, int kernel_size, int dilation, int num_frames)
  {
    Taps taps{};
    for (int k = 0; k < kernel_size; k++)
      for (int c = 0; c < C; c++)
        taps[k][c] = ring.plane(c) + ring.tap((kernel_size - 1 - k) * dilation, num_frames);
    return taps;
  }

  template <bool FirstLayer, bool HasNextLayer>
  void layer(int li, int num_frames, const Planes& head, const Planes& next) const
  {
    if (kKernelSizes[li] == 6)
      layer_frames<6, FirstLayer, HasNextLayer>(li, num_frames, head, next);
    else
      layer_frames<15, FirstLayer, HasNextLayer>(li, num_frames, head, next);
  }

  template <int K, bool FirstLayer, bool HasNextLayer>
  void layer_frames(int li, int num_frames, const Planes& head, const Planes& next) const
  {
    const auto& weights = _w.layers[li];
    const Taps taps = tap_planes(_rings[li], K, weights.dilation, num_frames);
    int f = 0;
    for (; f + kTileVectors * kLanes <= num_frames; f += kTileVectors * kLanes)
      layer_tile<kTileVectors, K, FirstLayer, HasNextLayer>(weights, taps, f, head, next);
    for (; f < num_frames; f += kLanes)
      layer_tile<1, K, FirstLayer, HasNextLayer>(weights, taps, f, head, next);
  }

  template <int V, int K, bool FirstLayer, bool HasNextLayer>
  void layer_tile(const PlanarLayerWeights<C>& weights, const Taps& taps, int f, const Planes& head,
                  const Planes& next) const
  {
    __m256 z[V][C];
    NAM_A2_AVX2_UNROLL
    for (int v = 0; v < V; v++)
      NAM_A2_AVX2_UNROLL
      for (int i = 0; i < C; i++)
        z[v][i] = _mm256_set1_ps(weights.conv_b[i]);

    const float* w = weights.conv_w.data();
    NAM_A2_AVX2_UNROLL
    for (int k = 0; k < K; k++)
      NAM_A2_AVX2_UNROLL
      for (int j = 0; j < C; j++)
        NAM_A2_AVX2_UNROLL
        for (int v = 0; v < V; v++)
        {
          const __m256 x = _mm256_loadu_ps(taps[k][j] + f + v * kLanes);
          NAM_A2_AVX2_UNROLL
          for (int i = 0; i < C; i++)
            z[v][i] = fma(z[v][i], x, w[(k * C + j) * C + i]);
        }

    NAM_A2_AVX2_UNROLL
    for (int v = 0; v < V; v++)
    {
      const int at = f + v * kLanes;
      const __m256 condition = _mm256_loadu_ps(_condition.data() + at);
      NAM_A2_AVX2_UNROLL
      for (int i = 0; i < C; i++)
      {
        z[v][i] = leaky_relu(fma(z[v][i], condition, weights.mixin_w[i]));
        const __m256 sum = FirstLayer ? z[v][i] : _mm256_add_ps(_mm256_loadu_ps(head[i] + at), z[v][i]);
        _mm256_storeu_ps(head[i] + at, sum);
      }
      if constexpr (HasNextLayer)
        NAM_A2_AVX2_UNROLL
        for (int i = 0; i < C; i++)
        {
          __m256 residual = _mm256_set1_ps(weights.l1x1_b[i]);
          NAM_A2_AVX2_UNROLL
          for (int j = 0; j < C; j++)
            residual = fma(residual, z[v][j], weights.l1x1_w[j * C + i]);
          const __m256 layer_input = _mm256_loadu_ps(taps[K - 1][i] + at);
          _mm256_storeu_ps(next[i] + at, _mm256_add_ps(layer_input, residual));
        }
    }
  }

  void head_rechannel(int num_frames)
  {
    const Taps taps = tap_planes(_head_ring, kHeadKernelSize, 1, num_frames);
    const __m256 scale = _mm256_set1_ps(_w.head_scale);
    for (int f = 0; f < num_frames; f += kLanes)
    {
      __m256 y = _mm256_set1_ps(_w.head_b);
      for (int k = 0; k < kHeadKernelSize; k++)
        for (int j = 0; j < C; j++)
          y = fma(y, _mm256_loadu_ps(taps[k][j] + f), _w.head_w[k][j]);
      _mm256_storeu_ps(_output.data() + f, _mm256_mul_ps(y, scale));
    }
  }

  PlanarWeights<C> _w;
  std::vector<float> _condition;
  std::vector<float> _output;
};

} // namespace

std::unique_ptr<DSP> create_a2_planar_model(int channels, std::vector<float> weights, double expected_sample_rate)
{
  if (channels == 3)
    return std::make_unique<A2PlanarAvx2<3>>(weights, expected_sample_rate);
  if (channels == 8)
    return std::make_unique<A2PlanarAvx2<8>>(weights, expected_sample_rate);
  return nullptr;
}

} // namespace a2_fast
} // namespace wavenet
} // namespace nam

#endif // NAM_A2_PLANAR_AVX2
