#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>


namespace {

inline uint32_t mantissa(uint32_t a) { return a & 0x7FFFFF; }

// Two radix passes covering the 23 mantissa bits: 12 + 11.
// The histograms (4096 + 2048 uint32 = 24KB) fit comfortably in L1/L2, and two
// scatter passes move less memory than three (the sort passes are memory-bound,
// so pass count ~ runtime).
constexpr int RADIX0_BITS = 12;
constexpr int RADIX1_BITS = 23 - RADIX0_BITS;
constexpr uint32_t RADIX0_SIZE = 1u << RADIX0_BITS;
constexpr uint32_t RADIX1_SIZE = 1u << RADIX1_BITS;
constexpr uint32_t RADIX0_MASK = RADIX0_SIZE - 1;
constexpr uint32_t RADIX1_MASK = RADIX1_SIZE - 1;

// Scratch buffers reused across calls (grow-only). Ensemble simulation calls
// this metric thousands of times with the same `len`, so per-call allocation —
// and std::vector's zero-fill, two hidden write passes — would dominate.
thread_local std::vector<uint32_t> scratch1;
thread_local std::vector<uint32_t> scratch2;

}  // namespace

/*
 * Fast, single-threaded implementation of the binary non-weighted ROC AUC metric.
 * The primary speed-up comes from a radix sort on the 23 bits of the mantissa of float values.
 * This function assumes y_true and y_pred are both of size `len`.
 * If entries in y_pred are outside the range [0.0, 1.0], they are treated as clamped into that range.
 * Inputs are read-only; callers may pass their own buffers without a defensive copy.
 */
double radix_roc_auc(const bool* y_true, const float* y_pred, size_t len) {

  if (scratch1.size() < len) {
    scratch1.resize(len);
    scratch2.resize(len);
  }
  uint32_t* __restrict storage1 = scratch1.data();
  uint32_t* __restrict storage2 = scratch2.data();

  // 24KB total; small enough for the stack, avoids a heap allocation per call
  uint32_t histogram0[RADIX0_SIZE] = {0};
  uint32_t histogram1[RADIX1_SIZE] = {0};

  // Single fused pass: clamp each prediction into [1.0, 2.0) to exploit the
  // IEEE-754 float layout (mantissa order == value order on that interval),
  // pack the bool label into bit 24 and the 23 mantissa bits into the LSBs,
  // and build both radix histograms.
  // The clamp is computed in double and rounded to float exactly as the
  // previous in-place version did, so scores are bit-identical to it.
  for (size_t i = 0; i < len; ++i) {
    const float clamped = static_cast<float>(
        std::clamp(static_cast<double>(y_pred[i]) + 1.0, 1.0,
                   2.0 - static_cast<double>(std::numeric_limits<float>::epsilon())));
    uint32_t bits;
    std::memcpy(&bits, &clamped, sizeof(bits));
    const uint32_t entry = (static_cast<uint32_t>(y_true[i]) << 24) | mantissa(bits);
    storage1[i] = entry;
    histogram0[entry & RADIX0_MASK]++;
    histogram1[(entry >> RADIX0_BITS) & RADIX1_MASK]++;
  }

  // Exclusive prefix sums turn the histograms into scatter offsets
  uint32_t sum0 = 0;
  for (uint32_t i = 0; i < RADIX0_SIZE; ++i) {
    const uint32_t count = histogram0[i];
    histogram0[i] = sum0;
    sum0 += count;
  }
  uint32_t sum1 = 0;
  for (uint32_t i = 0; i < RADIX1_SIZE; ++i) {
    const uint32_t count = histogram1[i];
    histogram1[i] = sum1;
    sum1 += count;
  }

  // Sort radix0 (least significant 12 bits)
  for (size_t i = 0; i < len; ++i) {
    const uint32_t entry = storage1[i];
    storage2[histogram0[entry & RADIX0_MASK]++] = entry;
  }

  // Sort radix1 (most significant 11 bits); result lands sorted in storage1
  for (size_t i = 0; i < len; ++i) {
    const uint32_t entry = storage2[i];
    storage1[histogram1[(entry >> RADIX0_BITS) & RADIX1_MASK]++] = entry;
  }

  // Perform binary non-weighted roc_auc summation on sorted entries
  uint64_t total_true_cnt = 0;
  uint64_t total_false_cnt = 0;
  uint64_t last_unique_true_cnt = 0;
  uint64_t last_unique_false_cnt = 0;
  uint64_t rect_auc = 0;
  uint64_t tri_auc = 0;

  for (size_t i = 0; i < len; ++i) {
    const uint32_t entry = storage1[len - 1 - i];
    const bool label = entry >> 24 & 0xFF;

    total_true_cnt += label;
    total_false_cnt += !label;
    rect_auc += !label * last_unique_true_cnt;

    // Avoid code branches from if statements by using branchless assignments
    const bool diff = (i == len - 1) || (mantissa(entry) != mantissa(storage1[len - 2 - i]));
    tri_auc += diff * (total_true_cnt - last_unique_true_cnt) * (total_false_cnt - last_unique_false_cnt);
    last_unique_true_cnt = diff * total_true_cnt + !diff * last_unique_true_cnt;
    last_unique_false_cnt = diff * total_false_cnt + !diff * last_unique_false_cnt;
  }

  return (rect_auc + tri_auc / 2.0) / (total_true_cnt * total_false_cnt);
}

/*
 * Exact binary non-weighted ROC AUC of float32 scores.
 * The kernel above ties two scores whose distance is below 2^-23 once they are moved into [1, 2), so it differs
 * from scikit-learn where probabilities are small (up to about 1e-5 on confident models). This one sorts the 31
 * bits of a non-negative float, whose order as an unsigned integer is the order of the values, in three radix
 * passes (11 + 11 + 9 bits), so two scores tie only when they are equal. The label takes the 32nd bit.
 * Returns -1 when a score is negative and -2 when one is NaN or infinite: the caller then scores another way.
 * Inputs are read-only.
 */
double radix_roc_auc_exact(const bool* y_true, const float* y_pred, size_t len) {
  constexpr int BITS0 = 11;
  constexpr int BITS1 = 11;
  constexpr int BITS2 = 9;
  constexpr uint32_t SIZE0 = 1u << BITS0;
  constexpr uint32_t SIZE1 = 1u << BITS1;
  constexpr uint32_t SIZE2 = 1u << BITS2;
  constexpr uint32_t KEY = 0x7FFFFFFFu;

  if (scratch1.size() < len) {
    scratch1.resize(len);
    scratch2.resize(len);
  }
  uint32_t* __restrict storage1 = scratch1.data();
  uint32_t* __restrict storage2 = scratch2.data();
  uint32_t histogram0[SIZE0] = {0};
  uint32_t histogram1[SIZE1] = {0};
  uint32_t histogram2[SIZE2] = {0};

  for (size_t i = 0; i < len; ++i) {
    uint32_t bits;
    std::memcpy(&bits, &y_pred[i], sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
      return -2.0;  // NaN or infinite
    }
    if (bits == 0x80000000u) {
      bits = 0;  // -0.0 ties with 0.0
    }
    if (bits >> 31) {
      return -1.0;  // negative
    }
    const uint32_t entry = (static_cast<uint32_t>(y_true[i]) << 31) | bits;
    storage1[i] = entry;
    histogram0[entry & (SIZE0 - 1)]++;
    histogram1[(entry >> BITS0) & (SIZE1 - 1)]++;
    histogram2[(entry >> (BITS0 + BITS1)) & (SIZE2 - 1)]++;
  }

  uint32_t sum0 = 0;
  for (uint32_t i = 0; i < SIZE0; ++i) {
    const uint32_t count = histogram0[i];
    histogram0[i] = sum0;
    sum0 += count;
  }
  uint32_t sum1 = 0;
  for (uint32_t i = 0; i < SIZE1; ++i) {
    const uint32_t count = histogram1[i];
    histogram1[i] = sum1;
    sum1 += count;
  }
  uint32_t sum2 = 0;
  for (uint32_t i = 0; i < SIZE2; ++i) {
    const uint32_t count = histogram2[i];
    histogram2[i] = sum2;
    sum2 += count;
  }
  for (size_t i = 0; i < len; ++i) {
    const uint32_t entry = storage1[i];
    storage2[histogram0[entry & (SIZE0 - 1)]++] = entry;
  }
  for (size_t i = 0; i < len; ++i) {
    const uint32_t entry = storage2[i];
    storage1[histogram1[(entry >> BITS0) & (SIZE1 - 1)]++] = entry;
  }
  for (size_t i = 0; i < len; ++i) {
    const uint32_t entry = storage1[i];
    storage2[histogram2[(entry >> (BITS0 + BITS1)) & (SIZE2 - 1)]++] = entry;
  }

  // The summation of the kernel above, from the highest score down, with ties on the whole key
  uint64_t total_true_cnt = 0;
  uint64_t total_false_cnt = 0;
  uint64_t last_unique_true_cnt = 0;
  uint64_t last_unique_false_cnt = 0;
  uint64_t rect_auc = 0;
  uint64_t tri_auc = 0;

  for (size_t i = 0; i < len; ++i) {
    const uint32_t entry = storage2[len - 1 - i];
    const bool label = entry >> 31;

    total_true_cnt += label;
    total_false_cnt += !label;
    rect_auc += !label * last_unique_true_cnt;

    const bool diff = (i == len - 1) || ((entry & KEY) != (storage2[len - 2 - i] & KEY));
    tri_auc += diff * (total_true_cnt - last_unique_true_cnt) * (total_false_cnt - last_unique_false_cnt);
    last_unique_true_cnt = diff * total_true_cnt + !diff * last_unique_true_cnt;
    last_unique_false_cnt = diff * total_false_cnt + !diff * last_unique_false_cnt;
  }

  return (rect_auc + tri_auc / 2.0) / (static_cast<double>(total_true_cnt) * static_cast<double>(total_false_cnt));
}

/*
 * Fused single-pass RMSE: sqrt(mean((a - b)^2)).
 * numpy needs three passes and two temporaries for the same expression; one fused
 * pass runs at memory bandwidth (~3-4x faster). Eight independent accumulator
 * lanes let the compiler vectorize the reduction without -ffast-math (which must
 * stay off: it would alter the float semantics of the ROC AUC kernel above).
 */
double fused_rmse(const double* a, const double* b, size_t len) {
  constexpr size_t LANES = 8;
  double acc[LANES] = {0.0};
  size_t i = 0;
  for (; i + LANES <= len; i += LANES) {
    for (size_t j = 0; j < LANES; ++j) {
      const double diff = a[i + j] - b[i + j];
      acc[j] += diff * diff;
    }
  }
  double total = 0.0;
  for (; i < len; ++i) {
    const double diff = a[i] - b[i];
    total += diff * diff;
  }
  for (size_t j = 0; j < LANES; ++j) {
    total += acc[j];
  }
  return std::sqrt(total / static_cast<double>(len));
}

extern "C" {
    double cpp_auc_ext(const float* ts, const bool* st, size_t len) {
        return radix_roc_auc(st, ts, len);
    }
    double cpp_auc_exact_ext(const float* ts, const bool* st, size_t len) {
        return radix_roc_auc_exact(st, ts, len);
    }
    double cpp_rmse_ext(const double* y_true, const double* y_pred, size_t len) {
        return fused_rmse(y_true, y_pred, len);
    }
}
