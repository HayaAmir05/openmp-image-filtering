#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>

// One call fills the interior of one output row using the original pixels.
template<int filter>
void filter_row(const uint8_t* input, uint8_t* output, int width, int y) {
    const auto* mid = input + size_t(y) * width;
    const auto* top = mid - width;
    const auto* low = mid + width;
    auto* row = output + size_t(y) * width;
    for (int x = 1; x < width - 1; ++x) {
        int cross = top[x] + low[x] + mid[x-1] + mid[x+1];
        int value;
        if constexpr (filter == 0) { // Mean of nine pixels
            int corners = top[x-1] + top[x+1] + low[x-1] + low[x+1];
            value = (corners + cross + mid[x]) / 9;
        } else if constexpr (filter == 1) { // Sharpen
            value = 5 * mid[x] - cross;
        } else { // Magnitude of the four-neighbour Laplacian
            value = std::abs(4 * mid[x] - cross);
        }
        row[x] = static_cast<uint8_t>(std::clamp(value, 0, 255));
    }
}

template<int filter>
void process(const uint8_t* input, uint8_t* output, int width, int height, int threads) {
    // Caller initializes output from input, preserving all four borders.
    if (threads == 0) {
        for (int y = 1; y < height - 1; ++y)
            filter_row<filter>(input, output, width, y);
    } else {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int y = 1; y < height - 1; ++y)
            filter_row<filter>(input, output, width, y);
    }
}

extern "C" void apply_filter(const uint8_t* input, uint8_t* output, int w, int h, int kind, int threads) {
    omp_set_dynamic(0);
    switch (kind) {
        case 0: process<0>(input, output, w, h, threads); break;
        case 1: process<1>(input, output, w, h, threads); break;
        case 2: process<2>(input, output, w, h, threads); break;
    }
}
