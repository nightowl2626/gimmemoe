#include "arm_dotbench.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace {
constexpr int kIn = 2048;
constexpr int kHidden = 768;
constexpr int kIters = 3;

void fillData(std::vector<int8_t> & a, std::vector<int8_t> & b) {
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<int8_t>((static_cast<int>(i * 13) % 31) - 15);
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b[i] = static_cast<int8_t>((static_cast<int>(i * 7) % 29) - 14);
    }
}

int32_t dotScalar(const int8_t * a, const int8_t * b, int n) {
    int32_t acc = 0;
    for (int i = 0; i < n; ++i) {
        acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return acc;
}

int32_t dotArm(const int8_t * a, const int8_t * b, int n) {
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const int8x16_t av = vld1q_s8(a + i);
        const int8x16_t bv = vld1q_s8(b + i);
        acc = vdotq_s32(acc, av, bv);
    }
    int32_t sum = vaddvq_s32(acc);
    for (; i < n; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
#else
    return dotScalar(a, b, n);
#endif
}

template <typename DotFn>
double runPass(DotFn dot, const std::vector<int8_t> & input, const std::vector<int8_t> & up, const std::vector<int8_t> & down, std::vector<int32_t> & hidden, std::vector<int32_t> & output) {
    const auto start = std::chrono::steady_clock::now();
    for (int iter = 0; iter < kIters; ++iter) {
        for (int h = 0; h < kHidden; ++h) {
            hidden[h] = dot(input.data(), up.data() + h * kIn, kIn);
        }
        for (int o = 0; o < kIn; ++o) {
            int32_t acc = 0;
            for (int h = 0; h < kHidden; ++h) {
                acc += hidden[h] * static_cast<int32_t>(down[o * kHidden + h]);
            }
            output[o] = acc;
        }
    }
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

std::string kernelName() {
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__ARM_FEATURE_DOTPROD)
    return "neon_dotprod";
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    return "neon_no_dotprod";
#else
    return "scalar_fallback";
#endif
}
}

std::string runArmDotBenchJson() {
    std::vector<int8_t> input(kIn);
    std::vector<int8_t> up(kHidden * kIn);
    std::vector<int8_t> down(kIn * kHidden);
    std::vector<int32_t> hidden_scalar(kHidden);
    std::vector<int32_t> hidden_arm(kHidden);
    std::vector<int32_t> out_scalar(kIn);
    std::vector<int32_t> out_arm(kIn);
    fillData(input, up);
    for (size_t i = 0; i < down.size(); ++i) {
        down[i] = static_cast<int8_t>((static_cast<int>(i * 5) % 23) - 11);
    }

    const double scalar_ms = runPass(dotScalar, input, up, down, hidden_scalar, out_scalar);
    const double arm_ms = runPass(dotArm, input, up, down, hidden_arm, out_arm);
    if (out_scalar != out_arm) {
        std::abort();
    }
    const double speedup = arm_ms > 0.0 ? scalar_ms / arm_ms : 0.0;

    std::ostringstream out;
    out << "{\"event\":\"arm_bench\",\"shape\":\"2048->768 + 768->2048\","
        << "\"scalar_ms\":" << scalar_ms
        << ",\"arm_ms\":" << arm_ms
        << ",\"speedup\":" << speedup
        << ",\"kernel\":\"" << kernelName() << "\"}";
    return out.str();
}
