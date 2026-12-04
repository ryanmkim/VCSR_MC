#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

// Device arrays use VCSRMC group ordering and 16 depth-major lanes per group.
// values are native FP64. local_col uses 0xff for padding; rows use -1.
struct VcsrFp64View {
    const int *item_begin, *item_end, *group_ptr, *depth, *segment_base, *rows;
    const uint8_t* local_col;
    const double* values;
    int m, n, items, segment_width;
};

enum class VcsrFp64BLoad { direct, staged };

// Enqueues C = A*B (including the zero-fill) on stream. B and C are contiguous,
// row-major device arrays with output_width columns. The caller owns all buffers.
hipError_t launch_vcsr_mc_fp64(VcsrFp64View A, const double* B, double* C,
                               int output_width, int tile_width, VcsrFp64BLoad load,
                               hipStream_t stream);

