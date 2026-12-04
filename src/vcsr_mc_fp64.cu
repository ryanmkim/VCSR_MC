#include "vcsr_mc_fp64.hpp"
#include <limits>

namespace {
using Acc4 = double __attribute__((ext_vector_type(4)));
constexpr int wave_size = 64;
constexpr int buffers = 3;

template<int SW, int Waves, int RT, bool Staged>
__global__ __launch_bounds__(Waves * wave_size)
void vcsr_mc_fp64(VcsrFp64View A, const double* __restrict__ B,
                  double* __restrict__ C, int O) {
    constexpr int threads = Waves * wave_size;
    constexpr int slab = Waves * 16;
    constexpr int kc = SW / 4;
    constexpr int a_stride = SW + 1;
    constexpr int a_vectors = 16 * a_stride * sizeof(double) / sizeof(uint4);
    constexpr int b_rows = 8;
    constexpr int b_stride = slab + 2;
    constexpr int wide_band = (!Staged && SW == 128) ? 1 : 2;
    constexpr int band_tiles = (kc * RT > 64) ? wide_band : RT;
    union Scratch {
        double a[buffers][16 * a_stride];
        double b[Staged ? b_rows * b_stride : 1];
    };
    __shared__ alignas(16) Scratch scratch;

    const int tid = threadIdx.x, lane = tid % wave_size;
    const int n = lane % 16, q = lane / 16;
    const int bc = (tid / wave_size) * 16 + n;
    const int gb = A.item_begin[blockIdx.x], ge = A.item_end[blockIdx.x];
    const size_t seg = A.segment_base[gb];
    const size_t first_col = size_t(blockIdx.y) * slab * RT;
    const uint4 zeros = make_uint4(0,0,0,0);

    #pragma unroll 1
    for (int band = 0; band < RT; band += band_tiles) {
        const size_t start = first_col + band * slab;
        if (start >= size_t(O)) break;
        double b[band_tiles][kc];
        #pragma unroll
        for (int t = 0; t < band_tiles; ++t) {
            const size_t col0 = start + t * slab;
            if constexpr (Staged) {
                #pragma unroll
                for (int r0 = 0; r0 < SW; r0 += b_rows) {
                    for (int e = tid; e < b_rows * slab / 2; e += threads) {
                        const int r = e / (slab / 2), c = 2 * (e % (slab / 2));
                        const size_t gr = seg + r0 + r, gc = col0 + c;
                        double2 v = make_double2(0.,0.);
                        if (gr < size_t(A.n) && gc < size_t(O)) {
                            const double* p = B + gr * O + gc;
                            if ((reinterpret_cast<uintptr_t>(p) & 15) == 0 && gc + 1 < size_t(O))
                                v = *reinterpret_cast<const double2*>(p);
                            else
                                v = make_double2(p[0], gc + 1 < size_t(O) ? p[1] : 0.);
                        }
                        *reinterpret_cast<double2*>(&scratch.b[r*b_stride+c]) = v;
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int j = 0; j < b_rows/4; ++j)
                        b[t][r0/4+j] = scratch.b[(4*j+q)*b_stride+bc];
                    __syncthreads();
                }
            } else {
                #pragma unroll
                for (int k = 0; k < kc; ++k) {
                    const size_t gr = seg + 4*k + q, col = col0 + bc;
                    b[t][k] = gr < size_t(A.n) && col < size_t(O) ? B[gr*O+col] : 0.;
                }
            }
        }

const int used = (ge-gb < buffers) ? ge-gb : buffers;
        auto* clear = reinterpret_cast<uint4*>(&scratch.a[0][0]);
        for (int i = tid; i < used*a_vectors; i += threads) clear[i] = zeros;
        __syncthreads();

        for (int g = gb; g < ge; ++g) {
            const int buf = (g-gb) % buffers;
            const size_t base = A.group_ptr[g];
            for (int i = tid; i < 16*A.depth[g]; i += threads) {
                const int local = A.local_col[base+i];
                if (local < SW) scratch.a[buf][(i%16)*a_stride+local] = A.values[base+i];
            }
            __syncthreads();
            if (g > gb && ge-g > 2) {
                auto* old = reinterpret_cast<uint4*>(&scratch.a[(g-1-gb)%buffers][0]);
                for (int i = tid; i < a_vectors; i += threads) old[i] = zeros;
            }
            Acc4 d[band_tiles] = {};
            #pragma unroll
            for (int k = 0; k < kc; ++k) {
                const double a = scratch.a[buf][n*a_stride+4*k+q];
                #pragma unroll
                for (int t = 0; t < band_tiles; ++t)
                    d[t] = __builtin_amdgcn_mfma_f64_16x16x4f64(a,b[t][k],d[t],0,0,0);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = A.rows[size_t(g)*16 + q + 4*i];
                #pragma unroll
                for (int t = 0; t < band_tiles; ++t) {
                    const size_t col = start + t*slab + bc;
                    if (row >= 0 && col < size_t(O))
                        __hip_atomic_fetch_add(C + size_t(row)*O + col, d[t][i],
                                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }
        if constexpr (band_tiles < RT)
            if (band + band_tiles < RT) __syncthreads();
    }
}

template<int SW, int Waves, int RT>
void dispatch_load(VcsrFp64View A, const double* B, double* C, int O,
                   VcsrFp64BLoad load, hipStream_t stream) {
    constexpr int tk = Waves*16*RT;
    const dim3 grid(A.items, 1+(O-1)/tk);
    if (load == VcsrFp64BLoad::direct)
        vcsr_mc_fp64<SW,Waves,RT,false><<<grid,Waves*wave_size,0,stream>>>(A,B,C,O);
    else
        vcsr_mc_fp64<SW,Waves,RT,true><<<grid,Waves*wave_size,0,stream>>>(A,B,C,O);
}

template<int SW>
void dispatch_tile(VcsrFp64View A, const double* B, double* C, int O, int tk,
                   VcsrFp64BLoad load, hipStream_t stream) {
    switch (tk) {
        case 16:  return dispatch_load<SW,1,1>(A,B,C,O,load,stream);
        case 32:  return dispatch_load<SW,2,1>(A,B,C,O,load,stream);
        case 64:  return dispatch_load<SW,4,1>(A,B,C,O,load,stream);
        case 128: return dispatch_load<SW,8,1>(A,B,C,O,load,stream);
        case 256: return dispatch_load<SW,8,2>(A,B,C,O,load,stream);
        case 512: return dispatch_load<SW,8,4>(A,B,C,O,load,stream);
    }
}
}

hipError_t launch_vcsr_mc_fp64(VcsrFp64View A, const double* B, double* C,
                               int O, int tk, VcsrFp64BLoad load, hipStream_t stream) {
    if (A.m < 0 || A.n < 0 || A.items < 0 || O <= 0 || tk < 16 || tk > 512 ||
        (tk & (tk-1)) || (load != VcsrFp64BLoad::direct && load != VcsrFp64BLoad::staged))
        return hipErrorInvalidValue;
    const int s = A.segment_width;
    if (s!=16 && s!=32 && s!=48 && s!=64 && s!=96 && s!=128) return hipErrorInvalidValue;
    if (A.items && (!A.m || !A.n || !B || !A.item_begin || !A.item_end || !A.group_ptr ||
                    !A.depth || !A.segment_base || !A.rows || !A.local_col || !A.values))
        return hipErrorInvalidValue;
    if (!A.m) return hipSuccess;
    const size_t max_rows = std::numeric_limits<size_t>::max() / sizeof(double) / O;
    if (!C || size_t(A.m)>max_rows || size_t(A.n)>max_rows) return hipErrorInvalidValue;
    const hipError_t clear = hipMemsetAsync(C,0,size_t(A.m)*O*sizeof(double),stream);
    if (clear != hipSuccess || !A.items) return clear;
    switch (s) {
        case 16:  dispatch_tile<16>(A,B,C,O,tk,load,stream); break;
        case 32:  dispatch_tile<32>(A,B,C,O,tk,load,stream); break;
        case 48:  dispatch_tile<48>(A,B,C,O,tk,load,stream); break;
        case 64:  dispatch_tile<64>(A,B,C,O,tk,load,stream); break;
        case 96:  dispatch_tile<96>(A,B,C,O,tk,load,stream); break;
        case 128: dispatch_tile<128>(A,B,C,O,tk,load,stream); break;
    }
    return hipGetLastError();
}

