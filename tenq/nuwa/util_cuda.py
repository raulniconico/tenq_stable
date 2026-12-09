import torch
from .util import svd, svd_random, power_law, inverse_power_law, matricise, tensorise, nmode_matricize
from .util import (m_m_m, t_m_m, hermite_polynomials, chebyshev_polynomials, laguerre_polynomials,
                   PchipInterpolator, Akima1DInterpolator, CubicSpline,
                   construction_polynomial, reconstruction_polynomial, POLYVAL, DTYPE)

########################################
#             optimisation             #
########################################

_optim_ext = None

_OPTIM_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#define MAX_DIMS 16
#define TILE 32
#define TILE_ROWS 8

__device__ __forceinline__ float  d_pow(float a, float b)   { return powf(a, b); }
__device__ __forceinline__ double d_pow(double a, double b) { return pow(a, b); }

// out = C * x^alpha
template <typename scalar_t>
__global__ void power_law_kernel(const scalar_t* __restrict__ x, scalar_t* __restrict__ out,
                                 scalar_t C, scalar_t alpha, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x)
        out[i] = C * d_pow(x[i], alpha);
}

// out = (y / C)^(1 / alpha)
template <typename scalar_t>
__global__ void inverse_power_law_kernel(const scalar_t* __restrict__ y, scalar_t* __restrict__ out,
                                         scalar_t inv_C, scalar_t inv_alpha, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x)
        out[i] = d_pow(y[i] * inv_C, inv_alpha);
}

// Tiled shared-memory transpose: in (rows x cols, row-major) -> out (cols x rows, row-major).
// The +1 column pad avoids shared-memory bank conflicts.
template <typename scalar_t>
__global__ void transpose_kernel(const scalar_t* __restrict__ in, scalar_t* __restrict__ out,
                                 int64_t rows, int64_t cols) {
    __shared__ scalar_t tile[TILE][TILE + 1];
    const int64_t bx = (int64_t)blockIdx.x * TILE, by = (int64_t)blockIdx.y * TILE;
    int64_t c = bx + threadIdx.x;
    for (int j = threadIdx.y; j < TILE; j += TILE_ROWS) {
        const int64_t r = by + j;
        if (r < rows && c < cols) tile[j][threadIdx.x] = in[r * cols + c];
    }
    __syncthreads();
    const int64_t r = by + threadIdx.x;
    for (int j = threadIdx.y; j < TILE; j += TILE_ROWS) {
        c = bx + j;
        if (c < cols && r < rows) out[c * rows + r] = tile[threadIdx.x][j];
    }
}

struct PermuteMeta {
    int64_t out_shape[MAX_DIMS];  // shape of the permuted tensor
    int64_t in_stride[MAX_DIMS];  // input stride for each permuted dim
    int ndim;
};

// Gather copy: out (contiguous, permuted shape) <- in (arbitrary strides).
template <typename scalar_t>
__global__ void permute_kernel(const scalar_t* __restrict__ in, scalar_t* __restrict__ out,
                               PermuteMeta meta, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        int64_t rem = i, off = 0;
        for (int d = meta.ndim - 1; d >= 0; --d) {
            const int64_t s = meta.out_shape[d];
            off += (rem % s) * meta.in_stride[d];
            rem /= s;
        }
        out[i] = in[off];
    }
}

static inline int grid_for(int64_t n, int threads) {
    return (int)std::max<int64_t>(1, std::min<int64_t>((n + threads - 1) / threads, 65535LL * 32));
}

torch::Tensor power_law_fused(torch::Tensor x, double C, double alpha) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    const c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    auto out = at::empty_like(x);
    const int64_t n = x.numel();
    if (n == 0) return out;
    const int threads = 256;
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "power_law_kernel", [&] {
        power_law_kernel<scalar_t><<<grid_for(n, threads), threads, 0, stream>>>(
            x.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), (scalar_t)C, (scalar_t)alpha, n);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor inverse_power_law_fused(torch::Tensor y, double C, double alpha) {
    TORCH_CHECK(y.is_cuda(), "y must be a CUDA tensor");
    const c10::cuda::CUDAGuard guard(y.device());
    y = y.contiguous();
    auto out = at::empty_like(y);
    const int64_t n = y.numel();
    if (n == 0) return out;
    const int threads = 256;
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(y.scalar_type(), "inverse_power_law_kernel", [&] {
        inverse_power_law_kernel<scalar_t><<<grid_for(n, threads), threads, 0, stream>>>(
            y.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
            (scalar_t)(1.0 / C), (scalar_t)(1.0 / alpha), n);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// in viewed as (rows x cols) -> contiguous (cols x rows)
torch::Tensor transpose2d_fused(torch::Tensor in, int64_t rows, int64_t cols) {
    TORCH_CHECK(in.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(in.numel() == rows * cols, "numel does not match rows * cols");
    const c10::cuda::CUDAGuard guard(in.device());
    in = in.contiguous();
    auto out = at::empty({cols, rows}, in.options());
    if (rows == 0 || cols == 0) return out;
    const dim3 block(TILE, TILE_ROWS);
    const dim3 grid((unsigned)((cols + TILE - 1) / TILE), (unsigned)((rows + TILE - 1) / TILE));
    TORCH_CHECK(grid.y <= 65535, "too many rows for transpose kernel");
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(at::kHalf, at::kBFloat16, at::kBool,
                                           in.scalar_type(), "transpose_kernel", [&] {
        transpose_kernel<scalar_t><<<grid, block, 0, stream>>>(
            in.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows, cols);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// permute(in, order) materialised contiguously, then reshaped to (row_dim, col_dim)
torch::Tensor permute_matricize_fused(torch::Tensor in, std::vector<int64_t> order,
                                      int64_t row_dim, int64_t col_dim) {
    TORCH_CHECK(in.is_cuda(), "input must be a CUDA tensor");
    const int nd = (int)in.dim();
    TORCH_CHECK(nd <= MAX_DIMS, "nmode_matricize_cuda supports at most 16 dims");
    TORCH_CHECK((int)order.size() == nd, "order must have one entry per dim");
    const c10::cuda::CUDAGuard guard(in.device());
    PermuteMeta meta;
    meta.ndim = nd;
    for (int d = 0; d < nd; ++d) {
        meta.out_shape[d] = in.size(order[d]);
        meta.in_stride[d] = in.stride(order[d]);
    }
    auto out = at::empty({row_dim, col_dim}, in.options());
    const int64_t n = in.numel();
    if (n == 0) return out;
    const int threads = 256;
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(at::kHalf, at::kBFloat16, at::kBool,
                                           in.scalar_type(), "permute_kernel", [&] {
        permute_kernel<scalar_t><<<grid_for(n, threads), threads, 0, stream>>>(
            in.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), meta, n);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_OPTIM_CPP_SRC = """
torch::Tensor power_law_fused(torch::Tensor x, double C, double alpha);
torch::Tensor inverse_power_law_fused(torch::Tensor y, double C, double alpha);
torch::Tensor transpose2d_fused(torch::Tensor in, int64_t rows, int64_t cols);
torch::Tensor permute_matricize_fused(torch::Tensor in, std::vector<int64_t> order, int64_t row_dim, int64_t col_dim);
"""


def _get_optim_ext():
    global _optim_ext
    if _optim_ext is None:
        from torch.utils.cpp_extension import load_inline
        _optim_ext = load_inline(
            name="tenq_optim_cuda",
            cpp_sources=_OPTIM_CPP_SRC,
            cuda_sources=_OPTIM_CUDA_SRC,
            functions=["power_law_fused", "inverse_power_law_fused",
                       "transpose2d_fused", "permute_matricize_fused"],
            verbose=False,
        )
    return _optim_ext


def _is_scalar(v) -> bool:
    return isinstance(v, (int, float)) or (isinstance(v, torch.Tensor) and v.numel() == 1)


def power_law_cuda(x, C, alpha):
    """
    CUDA version of power_law: C * x ** alpha, in one elementwise kernel.

    Needs a float32/float64 CUDA tensor x and scalar C, alpha; otherwise it
    falls back to power_law.

    :param x: torch.Tensor
    :param C: float, coefficient
    :param alpha: float, exponent
    :return: torch.Tensor, same shape as x
    """
    if not (isinstance(x, torch.Tensor) and x.is_cuda and x.dtype in (torch.float32, torch.float64)
            and _is_scalar(C) and _is_scalar(alpha)):
        return power_law(x, C, alpha)
    return _get_optim_ext().power_law_fused(x, float(C), float(alpha))


def inverse_power_law_cuda(y, C, alpha):
    """
    CUDA version of inverse_power_law: (y / C) ** (1 / alpha), in one elementwise kernel.

    Needs a float32/float64 CUDA tensor y and scalar C, alpha; otherwise it
    falls back to inverse_power_law.

    :param y: torch.Tensor
    :param C: float, coefficient
    :param alpha: float, exponent
    :return: torch.Tensor, same shape as y
    """
    if not (isinstance(y, torch.Tensor) and y.is_cuda and y.dtype in (torch.float32, torch.float64)
            and _is_scalar(C) and _is_scalar(alpha)):
        return inverse_power_law(y, C, alpha)
    return _get_optim_ext().inverse_power_law_fused(y, float(C), float(alpha))


def matricise_cuda(X_tensor: torch.Tensor) -> torch.Tensor:
    """
    CUDA version of matricise: (k0, k1, k2) -> (k1 * k2, k0).

    Unlike matricise (which returns a transposed view), the result is a
    contiguous copy made by a tiled shared-memory transpose kernel.
    Falls back to matricise for non-CUDA tensors.

    :param X_tensor: Input tensor of shape (k0, k1, k2)
    :return: contiguous matrix of shape (k1 * k2, k0)
    """
    if not X_tensor.is_cuda:
        return matricise(X_tensor)
    k0, k1, k2 = X_tensor.shape
    return _get_optim_ext().transpose2d_fused(X_tensor, k0, k1 * k2)


def tensorise_cuda(X_mat: torch.Tensor, X_tensor: torch.Tensor) -> torch.Tensor:
    """
    CUDA version of tensorise: (k1 * k2, k0) -> X_tensor.shape (k0, k1, k2).

    Inverse of matricise_cuda; the result is contiguous.
    Falls back to tensorise for non-CUDA tensors.

    :param X_mat: matrix of shape (k1 * k2, k0)
    :param X_tensor: tensor whose shape is the target shape
    :return: contiguous tensor of shape X_tensor.shape
    """
    if not X_mat.is_cuda:
        return tensorise(X_mat, X_tensor)
    rows, cols = X_mat.shape
    return _get_optim_ext().transpose2d_fused(X_mat, rows, cols).reshape(X_tensor.shape)


def nmode_matricize_cuda(tensor: torch.Tensor, modes: list) -> torch.Tensor:
    """
    CUDA version of nmode_matricize (same arguments and output).

    The permute + reshape is done as one gather kernel that reads the input
    with its own strides (no intermediate contiguous copy), and shapes are
    computed on the host (no .item() syncs). Supports up to 16 dims.
    Falls back to nmode_matricize for non-CUDA tensors.

    :param tensor: N-dimensional input tensor.
    :param modes: List of dimensions to keep in the rows (0-based indexing).
    :return: contiguous matricized tensor of shape (prod(shape[modes]), -1).
    """
    if not tensor.is_cuda or tensor.dim() > 16:
        return nmode_matricize(tensor, modes)
    shape = tensor.shape
    modes = sorted(int(m) for m in modes)
    rest = [m for m in range(tensor.dim()) if m not in modes]
    row_dim = 1
    for m in modes:
        row_dim *= shape[m]
    col_dim = 1
    for m in rest:
        col_dim *= shape[m]
    return _get_optim_ext().permute_matricize_fused(tensor, modes + rest, row_dim, col_dim)


########################################
#                  svd                 #
########################################

def svd_cuda(*args, **kwargs):
    return svd(*args, **kwargs)


_svd_random_ext = None

_SVD_RANDOM_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#define MAX_K 64

__device__ __forceinline__ float  d_sqrt(float x)  { return sqrtf(x); }
__device__ __forceinline__ double d_sqrt(double x) { return sqrt(x); }
__device__ __forceinline__ float  d_hypot(float a, float b)   { return hypotf(a, b); }
__device__ __forceinline__ double d_hypot(double a, double b) { return hypot(a, b); }
__device__ __forceinline__ float  d_abs(float x)  { return fabsf(x); }
__device__ __forceinline__ double d_abs(double x) { return fabs(x); }

template <typename T>
__device__ __forceinline__ T warp_sum(T v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);  // identical value on every lane
}

// One-sided (Hestenes) Jacobi SVD of a small rows x cols matrix R, in one block.
// R V = W = U diag(S)  =>  R = U diag(S) V^T.  Everything lives in shared memory;
// each warp orthogonalises one column pair per round-robin step.
// Outputs the top-r triplets sorted descending: S (r), U (rows x r), V (cols x r).
template <typename scalar_t>
__global__ void jacobi_svd_kernel(const scalar_t* __restrict__ R, int rows, int cols, int r,
                                  scalar_t* __restrict__ S, scalar_t* __restrict__ Uo,
                                  scalar_t* __restrict__ Vo, scalar_t tol, int max_sweeps) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    scalar_t* W = reinterpret_cast<scalar_t*>(smem_raw);  // column-major rows x cols
    scalar_t* V = W + rows * cols;                         // column-major cols x cols
    __shared__ scalar_t sig[MAX_K];
    __shared__ int order[MAX_K];
    __shared__ int rotated;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;

    for (int idx = tid; idx < rows * cols; idx += blockDim.x)
        W[(idx % cols) * rows + idx / cols] = R[idx];
    for (int idx = tid; idx < cols * cols; idx += blockDim.x)
        V[idx] = (idx % cols == idx / cols) ? scalar_t(1) : scalar_t(0);
    __syncthreads();

    const int kk = cols + (cols & 1);  // pad to even; index == cols is a dummy
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        if (tid == 0) rotated = 0;
        __syncthreads();
        for (int s = 0; s < kk - 1; ++s) {
            // round-robin pairing: every column appears exactly once per step
            for (int pr = warp; pr < kk / 2; pr += nwarps) {
                const int pb = kk - 1 - pr;
                const int p = pr == 0 ? 0 : ((pr - 1 + s) % (kk - 1)) + 1;
                const int q = ((pb - 1 + s) % (kk - 1)) + 1;
                if (p >= cols || q >= cols) continue;
                scalar_t* wp = W + p * rows;
                scalar_t* wq = W + q * rows;
                scalar_t a = 0, b = 0, g = 0;
                for (int i = lane; i < rows; i += 32) {
                    const scalar_t x = wp[i], y = wq[i];
                    a += x * x; b += y * y; g += x * y;
                }
                a = warp_sum(a); b = warp_sum(b); g = warp_sum(g);
                if (g == scalar_t(0) || d_abs(g) <= tol * d_sqrt(a * b)) continue;
                const scalar_t zeta = (b - a) / (2 * g);
                const scalar_t t = (zeta >= 0 ? scalar_t(1) : scalar_t(-1)) / (d_abs(zeta) + d_hypot(scalar_t(1), zeta));
                const scalar_t c = 1 / d_sqrt(1 + t * t), sn = c * t;
                for (int i = lane; i < rows; i += 32) {
                    const scalar_t x = wp[i], y = wq[i];
                    wp[i] = c * x - sn * y; wq[i] = sn * x + c * y;
                }
                scalar_t* vp = V + p * cols;
                scalar_t* vq = V + q * cols;
                for (int i = lane; i < cols; i += 32) {
                    const scalar_t x = vp[i], y = vq[i];
                    vp[i] = c * x - sn * y; vq[i] = sn * x + c * y;
                }
                if (lane == 0) rotated = 1;
            }
            __syncthreads();
        }
        const bool done = (rotated == 0);
        __syncthreads();
        if (done) break;
    }

    // singular values = column norms of W
    for (int c = warp; c < cols; c += nwarps) {
        scalar_t a = 0;
        for (int i = lane; i < rows; i += 32) a += W[c * rows + i] * W[c * rows + i];
        a = warp_sum(a);
        if (lane == 0) sig[c] = d_sqrt(a);
    }
    __syncthreads();
    if (tid == 0) {  // insertion sort, descending (cols <= 64)
        for (int c = 0; c < cols; ++c) order[c] = c;
        for (int i = 1; i < cols; ++i) {
            const int key = order[i]; int j = i - 1;
            while (j >= 0 && sig[order[j]] < sig[key]) { order[j + 1] = order[j]; --j; }
            order[j + 1] = key;
        }
    }
    __syncthreads();

    for (int j = tid; j < r; j += blockDim.x) S[j] = sig[order[j]];
    for (int idx = tid; idx < rows * r; idx += blockDim.x) {
        const int i = idx / r, c = order[idx % r];
        const scalar_t sc = sig[c];
        Uo[idx] = sc > scalar_t(0) ? W[c * rows + i] / sc : scalar_t(0);
    }
    for (int idx = tid; idx < cols * r; idx += blockDim.x)
        Vo[idx] = V[order[idx % r] * cols + idx / r];
}

std::vector<torch::Tensor> svd_random_fused(torch::Tensor A, int64_t r, int64_t p, int64_t q) {
    TORCH_CHECK(A.is_cuda() && A.dim() == 2, "A must be a 2D CUDA tensor");
    const int64_t m = A.size(0), n = A.size(1);
    const int64_t k = std::min<int64_t>(r + p, std::min(m, n));
    TORCH_CHECK(k <= MAX_K, "r + p must be <= 64 for svd_random_cuda");
    r = std::min(r, k);

    // range finder (cuBLAS GEMM + cuSOLVER Householder QR), no host syncs
    auto omega = at::randn({n, k}, A.options());
    auto Q = std::get<0>(at::linalg_qr(at::matmul(A, omega)));
    for (int64_t it = 0; it < q; ++it) {
        auto Z = std::get<0>(at::linalg_qr(at::matmul(A.t(), Q)));
        Q = std::get<0>(at::linalg_qr(at::matmul(A, Z)));
    }
    // B^T = A^T Q = Q2 R  (n x k),  then  B = R^T Q2^T
    auto qr = at::linalg_qr(at::matmul(A.t(), Q));
    auto Q2 = std::get<0>(qr);
    auto R = std::get<1>(qr).contiguous();

    // R = Ur S Vr^T  (custom kernel)  =>  B = Vr S (Q2 Ur)^T
    const int rows = R.size(0), cols = R.size(1);
    auto S = at::empty({r}, A.options());
    auto Ur = at::empty({rows, r}, A.options());
    auto Vr = at::empty({cols, r}, A.options());
    const int kk = cols + (cols & 1);
    const int threads = 32 * std::max(1, std::min(32, kk / 2));
    const size_t smem = (size_t)(rows * cols + cols * cols) * A.element_size();
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(A.scalar_type(), "jacobi_svd_kernel", [&] {
        C10_CUDA_CHECK(cudaFuncSetAttribute(jacobi_svd_kernel<scalar_t>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        const scalar_t tol = std::sqrt((scalar_t)cols) * std::numeric_limits<scalar_t>::epsilon();
        jacobi_svd_kernel<scalar_t><<<1, threads, smem, stream>>>(
            R.data_ptr<scalar_t>(), rows, cols, (int)r,
            S.data_ptr<scalar_t>(), Ur.data_ptr<scalar_t>(), Vr.data_ptr<scalar_t>(), tol, 30);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto U = at::matmul(Q, Vr);                // m x r
    auto Vh = at::matmul(Ur.t(), Q2.t());      // r x n
    return {U, S, Vh};
}
"""


def svd_random_cuda(A_t: torch.Tensor,
                    r: int,
                    p: int,
                    full_matrices: bool = False,
                    q: int = 0) \
        -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused CUDA version of svd_random (same arguments and outputs).

    The whole pipeline runs in one C++ call with no CPU-GPU syncs. The small SVD
    is done as QR of B^T plus a one-block shared-memory Jacobi SVD kernel,
    instead of torch.linalg.svd. Needs a float32/float64 CUDA tensor and
    r + p <= 64; otherwise it falls back to svd_random. The kernel is compiled
    on first call and cached by torch.

    If A_t has rank < r, the extra rows of Vh are zero (U stays orthonormal).

    :param A_t: torch.Tensor, (m, n) matrix
    :param r: int, target rank
    :param p: int, oversampling
    :param full_matrices: bool, unused (kept for drop-in compatibility)
    :param q: int, number of power iterations
    :return: U (m, r), sigma (r,), Vh (r, n)
    """
    if not (A_t.is_cuda and A_t.dim() == 2 and A_t.dtype in (torch.float32, torch.float64)
            and int(r) + int(p) <= 64):
        return svd_random(A_t, r, p, full_matrices=full_matrices, q=q)
    global _svd_random_ext
    if _svd_random_ext is None:
        from torch.utils.cpp_extension import load_inline
        _svd_random_ext = load_inline(
            name="tenq_svd_random_cuda",
            cpp_sources="std::vector<torch::Tensor> svd_random_fused(torch::Tensor A, int64_t r, int64_t p, int64_t q);",
            cuda_sources=_SVD_RANDOM_CUDA_SRC,
            functions=["svd_random_fused"],
            verbose=False,
        )
    U, sigma, Vh = _svd_random_ext.svd_random_fused(A_t, int(r), int(p), int(q))
    return U, sigma, Vh


########################################
#             decomposition            #
########################################

_decomp_ext = None

_DECOMP_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

template <typename T>
__device__ __forceinline__ T warp_sum(T v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One warp per index entry p:
//   idx -> (batch, a, b);  values[p % v0, p / v0] += sum_ij B[batch,i,j] U_l[a,i] U_r[b,j]
// Positions p are unique, so the update needs no atomics.
template <typename scalar_t>
__global__ void t_m_m_kernel(const int64_t* __restrict__ index, int64_t n,
                             const scalar_t* __restrict__ B, const scalar_t* __restrict__ Ul,
                             const scalar_t* __restrict__ Ur, scalar_t* __restrict__ values,
                             int64_t v0, int64_t vs0, int64_t vs1,
                             int64_t nr, int64_t nlnr, int k1, int k2) {
    const int lane = threadIdx.x & 31;
    const int64_t nwarps = ((int64_t)gridDim.x * blockDim.x) >> 5;
    const int kk = k1 * k2;
    for (int64_t p = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; p < n; p += nwarps) {
        const int64_t idx = index[p];
        const int64_t batch = idx / nlnr, rem = idx % nlnr;
        const scalar_t* Bb = B + batch * kk;
        const scalar_t* ul = Ul + (rem / nr) * k1;
        const scalar_t* ur = Ur + (rem % nr) * k2;
        scalar_t acc = 0;
        for (int e = lane; e < kk; e += 32) acc += Bb[e] * ul[e / k2] * ur[e % k2];
        acc = warp_sum(acc);
        if (lane == 0) values[(p % v0) * vs0 + (p / v0) * vs1] += acc;
    }
}

// Backward of t_m_m, one warp per index entry p, with g = dvalues[p % v0, p / v0]:
//   dB[batch,i,j] += g U_l[a,i] U_r[b,j]
//   dU_l[a,i]     += g sum_j B[batch,i,j] U_r[b,j]
//   dU_r[b,j]     += g sum_i B[batch,i,j] U_l[a,i]
// dB has only k0*k1*k2 entries hit by every p, so when it fits it is accumulated per block
// in shared memory first and flushed once (far fewer contended global atomics).
template <typename scalar_t>
__global__ void t_m_m_backward_kernel(const int64_t* __restrict__ index, int64_t n,
                                      const scalar_t* __restrict__ B, const scalar_t* __restrict__ Ul,
                                      const scalar_t* __restrict__ Ur, const scalar_t* __restrict__ G,
                                      int64_t v0, int64_t gs0, int64_t gs1,
                                      scalar_t* __restrict__ gB, scalar_t* __restrict__ gUl,
                                      scalar_t* __restrict__ gUr,
                                      int64_t nr, int64_t nlnr, int k1, int k2, int64_t nB, bool smem_gB) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    scalar_t* sB = reinterpret_cast<scalar_t*>(smem_raw);
    const int lane = threadIdx.x & 31;
    const int kk = k1 * k2;
    if (gB != nullptr && smem_gB) {
        for (int64_t e = threadIdx.x; e < nB; e += blockDim.x) sB[e] = 0;
        __syncthreads();
    }
    scalar_t* accB = smem_gB ? sB : gB;
    const int64_t nwarps = ((int64_t)gridDim.x * blockDim.x) >> 5;
    for (int64_t p = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; p < n; p += nwarps) {
        const scalar_t g = G[(p % v0) * gs0 + (p / v0) * gs1];
        if (g == scalar_t(0)) continue;
        const int64_t idx = index[p];
        const int64_t batch = idx / nlnr, rem = idx % nlnr, a = rem / nr, b = rem % nr;
        const scalar_t* Bb = B + batch * kk;
        const scalar_t* ul = Ul + a * k1;
        const scalar_t* ur = Ur + b * k2;
        if (gB != nullptr)
            for (int e = lane; e < kk; e += 32) atomicAdd(accB + batch * kk + e, g * ul[e / k2] * ur[e % k2]);
        if (gUl != nullptr)
            for (int i = lane; i < k1; i += 32) {
                scalar_t acc = 0;
                for (int j = 0; j < k2; ++j) acc += Bb[i * k2 + j] * ur[j];
                atomicAdd(gUl + a * k1 + i, g * acc);
            }
        if (gUr != nullptr)
            for (int j = lane; j < k2; j += 32) {
                scalar_t acc = 0;
                for (int i = 0; i < k1; ++i) acc += Bb[i * k2 + j] * ul[i];
                atomicAdd(gUr + b * k2 + j, g * acc);
            }
    }
    if (gB != nullptr && smem_gB) {
        __syncthreads();
        for (int64_t e = threadIdx.x; e < nB; e += blockDim.x)
            if (sB[e] != scalar_t(0)) atomicAdd(gB + e, sB[e]);
    }
}

// B_t[t,i,j] = sum_{a,b} U_t[a*nr+b, t] U_l[a,i] U_r[b,j], as two cuBLAS GEMMs
torch::Tensor m_m_m_fused(torch::Tensor U_t, torch::Tensor U_l, torch::Tensor U_r) {
    TORCH_CHECK(U_t.dim() == 2 && U_l.dim() == 2 && U_r.dim() == 2, "inputs must be 2D");
    const int64_t nl = U_l.size(0), k1 = U_l.size(1), nr = U_r.size(0), k2 = U_r.size(1), T = U_t.size(1);
    TORCH_CHECK(U_t.size(0) == nl * nr, "U_t.shape[0] must equal U_l.shape[0] * U_r.shape[0]");
    const c10::cuda::CUDAGuard guard(U_t.device());
    auto X = at::matmul(U_l.t(), U_t.reshape({nl, nr * T}));             // (k1, nr*T)
    X = X.view({k1, nr, T}).permute({0, 2, 1}).reshape({k1 * T, nr});    // (k1*T, nr)
    auto Y = at::matmul(X, U_r).view({k1, T, k2});                       // (k1, T, k2)
    return Y.permute({1, 0, 2}).contiguous();                            // (T, k1, k2)
}

torch::Tensor t_m_m_fused(torch::Tensor index, torch::Tensor B, torch::Tensor U_l,
                          torch::Tensor U_r, torch::Tensor values) {
    TORCH_CHECK(values.is_cuda() && values.dim() == 2, "values must be a 2D CUDA tensor");
    TORCH_CHECK(B.dim() == 3, "B must be 3D");
    const c10::cuda::CUDAGuard guard(values.device());
    const int64_t n = index.numel();
    TORCH_CHECK(n <= values.numel(), "index has more entries than values");
    if (n == 0) return values;
    auto idx = index.reshape(-1).to(at::kLong).contiguous();
    B = B.contiguous(); U_l = U_l.contiguous(); U_r = U_r.contiguous();
    const int k1 = B.size(1), k2 = B.size(2);
    const int threads = 256;
    const int blocks = (int)std::min<int64_t>((n * 32 + threads - 1) / threads, 65535LL * 16);
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "t_m_m_kernel", [&] {
        t_m_m_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            idx.data_ptr<int64_t>(), n, B.data_ptr<scalar_t>(), U_l.data_ptr<scalar_t>(),
            U_r.data_ptr<scalar_t>(), values.data_ptr<scalar_t>(),
            values.size(0), values.stride(0), values.stride(1),
            U_r.size(0), U_l.size(0) * U_r.size(0), k1, k2);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return values;
}

// returns {dB, dU_l, dU_r}; an undefined tensor where the gradient is not needed
std::vector<torch::Tensor> t_m_m_backward(torch::Tensor index, torch::Tensor B, torch::Tensor U_l,
                                          torch::Tensor U_r, torch::Tensor grad,
                                          bool need_B, bool need_Ul, bool need_Ur) {
    const c10::cuda::CUDAGuard guard(grad.device());
    auto idx = index.reshape(-1).to(at::kLong).contiguous();
    B = B.contiguous(); U_l = U_l.contiguous(); U_r = U_r.contiguous();
    torch::Tensor gB, gUl, gUr;
    if (need_B)  gB  = at::zeros_like(B);
    if (need_Ul) gUl = at::zeros_like(U_l);
    if (need_Ur) gUr = at::zeros_like(U_r);
    const int64_t n = idx.numel();
    if (n == 0 || !(need_B || need_Ul || need_Ur)) return {gB, gUl, gUr};
    const int k1 = B.size(1), k2 = B.size(2);
    const int64_t nB = B.numel();
    const int threads = 256;
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    const size_t smem = need_B ? (size_t)nB * B.element_size() : 0;
    const bool smem_gB = need_B && smem <= (size_t)prop->sharedMemPerBlockOptin;
    // few, long-lived blocks so the shared-memory dB flush is amortised over many entries
    const int64_t want = (n * 32 + threads - 1) / threads;
    const int blocks = (int)std::max<int64_t>(1, std::min<int64_t>(want, (int64_t)prop->multiProcessorCount * 4));
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(B.scalar_type(), "t_m_m_backward_kernel", [&] {
        if (smem_gB)
            C10_CUDA_CHECK(cudaFuncSetAttribute(t_m_m_backward_kernel<scalar_t>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        t_m_m_backward_kernel<scalar_t><<<blocks, threads, smem_gB ? smem : 0, stream>>>(
            idx.data_ptr<int64_t>(), n, B.data_ptr<scalar_t>(), U_l.data_ptr<scalar_t>(),
            U_r.data_ptr<scalar_t>(), grad.data_ptr<scalar_t>(),
            grad.size(0), grad.stride(0), grad.stride(1),
            need_B ? gB.data_ptr<scalar_t>() : nullptr,
            need_Ul ? gUl.data_ptr<scalar_t>() : nullptr,
            need_Ur ? gUr.data_ptr<scalar_t>() : nullptr,
            U_r.size(0), U_l.size(0) * U_r.size(0), k1, k2, nB, smem_gB);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gB, gUl, gUr};
}
"""

_DECOMP_CPP_SRC = """
torch::Tensor m_m_m_fused(torch::Tensor U_t, torch::Tensor U_l, torch::Tensor U_r);
torch::Tensor t_m_m_fused(torch::Tensor index, torch::Tensor B, torch::Tensor U_l, torch::Tensor U_r, torch::Tensor values);
std::vector<torch::Tensor> t_m_m_backward(torch::Tensor index, torch::Tensor B, torch::Tensor U_l, torch::Tensor U_r, torch::Tensor grad, bool need_B, bool need_Ul, bool need_Ur);
"""


def _get_decomp_ext():
    global _decomp_ext
    if _decomp_ext is None:
        from torch.utils.cpp_extension import load_inline
        _decomp_ext = load_inline(
            name="tenq_decomp_cuda",
            cpp_sources=_DECOMP_CPP_SRC,
            cuda_sources=_DECOMP_CUDA_SRC,
            functions=["m_m_m_fused", "t_m_m_fused", "t_m_m_backward"],
            verbose=False,
        )
    return _decomp_ext


def _cuda_float(*ts, half: bool = False) -> bool:
    ok = (torch.float32, torch.float64, torch.float16, torch.bfloat16) if half else (torch.float32, torch.float64)
    return all(isinstance(t, torch.Tensor) and t.is_cuda and t.dtype in ok for t in ts)


def m_m_m_cuda(U_t: torch.Tensor, U_l: torch.Tensor, U_r: torch.Tensor) -> torch.Tensor:
    """
    CUDA version of m_m_m (same arguments and output).

    Instead of the k1 * k2 loop of kron + matvec, the contraction
    B_t[t, i, j] = sum_{a,b} U_t[a*n_r + b, t] U_l[a, i] U_r[b, j]
    is done as two cuBLAS GEMMs in one C++ call. Stays differentiable.
    Falls back to m_m_m for non-CUDA or non-float32/64 tensors.

    :param U_t: torch.Tensor, transformation matrix (n_l * n_r, k0)
    :param U_l: torch.Tensor, left matrix (n_l, k1)
    :param U_r: torch.Tensor, right matrix (n_r, k2)
    :return: torch.Tensor, (k0, k1, k2)
    """
    if not _cuda_float(U_t, U_l, U_r):
        return m_m_m(U_t, U_l, U_r)
    return _get_decomp_ext().m_m_m_fused(U_t, U_l.to(U_t.dtype), U_r.to(U_t.dtype))


class _TMMFunction(torch.autograd.Function):
    """
    Autograd wrapper for the t_m_m kernel. `values` is updated in place (as in
    t_m_m), so it is marked dirty; its gradient passes through unchanged.
    """

    @staticmethod
    def forward(ctx, index, B, U_l, U_r, values):
        ext = _get_decomp_ext()
        ext.t_m_m_fused(index, B, U_l, U_r, values)
        ctx.save_for_backward(index, B, U_l, U_r)
        ctx.mark_dirty(values)
        return values

    @staticmethod
    def backward(ctx, grad):
        index, B, U_l, U_r = ctx.saved_tensors
        need_B, need_Ul, need_Ur, need_v = ctx.needs_input_grad[1:5]
        gB = gUl = gUr = None
        if need_B or need_Ul or need_Ur:
            gB, gUl, gUr = _get_decomp_ext().t_m_m_backward(index, B, U_l, U_r, grad.contiguous(),
                                                            need_B, need_Ul, need_Ur)
        return (None,
                gB if need_B else None,
                gUl if need_Ul else None,
                gUr if need_Ur else None,
                grad if need_v else None)


def t_m_m_cuda(index: torch.Tensor,
               B: torch.Tensor,
               U_l: torch.Tensor,
               U_r: torch.Tensor,
               values: torch.Tensor,
               chunk_size: int = 8192) -> torch.Tensor:
    """
    CUDA version of t_m_m (same arguments and output; updates `values` in place).

    One warp per index entry gathers B[batch], U_l[a], U_r[b], reduces
    sum_ij B[batch,i,j] U_l[a,i] U_r[b,j] with warp shuffles and adds it to
    values[p % n_t, p // n_t]. No chunking or intermediate tensors are needed;
    `chunk_size` is ignored. Indices must be non-negative and in range (not
    checked on the GPU). Differentiable w.r.t. B, U_l, U_r and values
    (backward is a CUDA kernel too); when no gradient is needed the kernel is
    called directly without autograd bookkeeping.
    Falls back to t_m_m for non-CUDA or non-float32/64 tensors.

    :param index: Tensor of indices (1D tensor)
    :param B: Tensor B of shape (k0, k1, k2)
    :param U_l: Left transformation matrix of shape (n_l, k1)
    :param U_r: Right transformation matrix of shape (n_r, k2)
    :param values: 2D Tensor of shape (n_t, k0), where results will be accumulated
    :param chunk_size: unused (kept for drop-in compatibility)
    :return: Updated `values` tensor
    """
    if not (_cuda_float(B, U_l, U_r, values) and index.is_cuda):
        return t_m_m(index, B, U_l, U_r, values, chunk_size)
    dt = values.dtype
    B, U_l, U_r = B.to(dt), U_l.to(dt), U_r.to(dt)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (B, U_l, U_r, values)):
        return _TMMFunction.apply(index, B, U_l, U_r, values)
    return _get_decomp_ext().t_m_m_fused(index, B, U_l, U_r, values)


########################################
#              polynomial              #
########################################

_poly_ext = None

_POLY_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <ATen/OpMathType.h>

#define POLY_HERM 0
#define POLY_CHEB 1
#define POLY_LAGU 2

template <typename T> __device__ __forceinline__ T d_abs(T x) { return x < T(0) ? -x : x; }
template <typename T> __device__ __forceinline__ int d_sign(T x) { return (x > T(0)) - (x < T(0)); }

static inline int grid_for(int64_t n, int threads) {
    return (int)std::max<int64_t>(1, std::min<int64_t>((n + threads - 1) / threads, 65535LL * 32));
}

#define GRID_LOOP(i, n) \
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < (n); i += (int64_t)gridDim.x * blockDim.x)

// One thread per sample: run the three-term recurrence in registers, write row (deg+1).
template <typename scalar_t>
__global__ void poly_kernel(const scalar_t* __restrict__ x, scalar_t* __restrict__ out,
                            int64_t n, int deg, int kind) {
    using acc_t = at::opmath_type<scalar_t>;
    GRID_LOOP(i, n) {
        const acc_t xi = static_cast<acc_t>(x[i]);
        scalar_t* o = out + i * (deg + 1);
        acc_t p0 = 1;
        o[0] = static_cast<scalar_t>(p0);
        if (deg == 0) continue;
        acc_t p1 = kind == POLY_HERM ? 2 * xi : (kind == POLY_CHEB ? xi : 1 - xi);
        o[1] = static_cast<scalar_t>(p1);
        for (int k = 2; k <= deg; ++k) {
            acc_t p2;
            if (kind == POLY_HERM)      p2 = 2 * xi * p1 - 2 * (k - 1) * p0;
            else if (kind == POLY_CHEB) p2 = 2 * xi * p1 - p0;
            else                        p2 = ((2 * k - 1 - xi) * p1 - (k - 1) * p0) / k;
            o[k] = static_cast<scalar_t>(p2); p0 = p1; p1 = p2;
        }
    }
}

// Derivatives P'_k(x), one thread per sample, from the derivative of the same recurrence:
//   P_k = (a_k x + b_k) P_{k-1} - c_k P_{k-2}  =>  P'_k = a_k P_{k-1} + (a_k x + b_k) P'_{k-1} - c_k P'_{k-2}
template <typename scalar_t>
__global__ void poly_deriv_kernel(const scalar_t* __restrict__ x, scalar_t* __restrict__ out,
                                  int64_t n, int deg, int kind) {
    using acc_t = at::opmath_type<scalar_t>;
    GRID_LOOP(i, n) {
        const acc_t xi = static_cast<acc_t>(x[i]);
        scalar_t* o = out + i * (deg + 1);
        o[0] = scalar_t(0);
        if (deg == 0) continue;
        acc_t p0 = 1, p1 = kind == POLY_HERM ? 2 * xi : (kind == POLY_CHEB ? xi : 1 - xi);
        acc_t d0 = 0, d1 = kind == POLY_HERM ? acc_t(2) : (kind == POLY_CHEB ? acc_t(1) : acc_t(-1));
        o[1] = static_cast<scalar_t>(d1);
        for (int k = 2; k <= deg; ++k) {
            acc_t p2, d2;
            if (kind == POLY_HERM) {
                p2 = 2 * xi * p1 - 2 * (k - 1) * p0;
                d2 = 2 * p1 + 2 * xi * d1 - 2 * (k - 1) * d0;
            } else if (kind == POLY_CHEB) {
                p2 = 2 * xi * p1 - p0;
                d2 = 2 * p1 + 2 * xi * d1 - d0;
            } else {
                p2 = ((2 * k - 1 - xi) * p1 - (k - 1) * p0) / k;
                d2 = (-p1 + (2 * k - 1 - xi) * d1 - (k - 1) * d0) / k;
            }
            o[k] = static_cast<scalar_t>(d2);
            p0 = p1; p1 = p2; d0 = d1; d1 = d2;
        }
    }
}

// U_t[q, c] = sum_k P_k(x_q) U_c[k, c]: one thread per (query, column) runs the recurrence and
// accumulates on the fly, so the (n x deg+1) basis matrix H is never materialised.
template <typename scalar_t>
__global__ void poly_eval_kernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ Uc,
                                 scalar_t* __restrict__ out, int64_t nq, int64_t m, int deg, int kind) {
    using acc_t = at::opmath_type<scalar_t>;
    GRID_LOOP(e, nq * m) {
        const int64_t q = e / m, c = e % m;
        const acc_t xi = static_cast<acc_t>(x[q]);
        acc_t p0 = 1, acc = static_cast<acc_t>(Uc[c]);
        if (deg > 0) {
            acc_t p1 = kind == POLY_HERM ? 2 * xi : (kind == POLY_CHEB ? xi : 1 - xi);
            acc += p1 * static_cast<acc_t>(Uc[m + c]);
            for (int k = 2; k <= deg; ++k) {
                acc_t p2;
                if (kind == POLY_HERM)      p2 = 2 * xi * p1 - 2 * (k - 1) * p0;
                else if (kind == POLY_CHEB) p2 = 2 * xi * p1 - p0;
                else                        p2 = ((2 * k - 1 - xi) * p1 - (k - 1) * p0) / k;
                acc += p2 * static_cast<acc_t>(Uc[k * m + c]);
                p0 = p1; p1 = p2;
            }
        }
        out[e] = static_cast<scalar_t>(acc);
    }
}

// Cubic Hermite evaluation, one thread per (query, column); binary search for the interval.
// fp16/bf16 are loaded/stored as is but all math runs in acc_t (float), so h*h cannot overflow.
template <typename scalar_t>
__global__ void hermite_eval_kernel(const scalar_t* __restrict__ xs_, const scalar_t* __restrict__ y_,
                                    const scalar_t* __restrict__ d_, int64_t n, int64_t m,
                                    const scalar_t* __restrict__ xq, scalar_t* __restrict__ out,
                                    int64_t nq, bool extrapolate) {
    using acc_t = at::opmath_type<scalar_t>;
    const auto xs = [&](int64_t k) { return static_cast<acc_t>(xs_[k]); };
    const auto y  = [&](int64_t k) { return static_cast<acc_t>(y_[k]); };
    const auto d  = [&](int64_t k) { return static_cast<acc_t>(d_[k]); };
    GRID_LOOP(e, nq * m) {
        const int64_t q = e / m, c = e % m;
        const acc_t xv = static_cast<acc_t>(xq[q]);
        int64_t lo = 0, hi = n;                 // upper_bound (searchsorted right=True)
        while (lo < hi) { const int64_t mid = (lo + hi) >> 1; if (xs(mid) > xv) hi = mid; else lo = mid + 1; }
        int64_t i = lo - 1;
        i = i < 0 ? 0 : (i > n - 2 ? n - 2 : i);
        const acc_t h = xs(i + 1) - xs(i), t = xv - xs(i);
        const acc_t y0 = y(i * m + c), y1 = y((i + 1) * m + c);
        const acc_t d0 = d(i * m + c), d1 = d((i + 1) * m + c);
        const acc_t s = (y1 - y0) / h;
        const acc_t c2 = (3 * s - 2 * d0 - d1) / h;
        const acc_t c3 = (d0 + d1 - 2 * s) / (h * h);
        acc_t v = y0 + t * (d0 + t * (c2 + t * c3));
        if (!extrapolate && (xv < xs(0) || xv > xs(n - 1))) v = NAN;
        out[e] = static_cast<scalar_t>(v);
    }
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t slope(const scalar_t* x, const scalar_t* y, int64_t m, int64_t j, int64_t c) {
    return (y[(j + 1) * m + c] - y[j * m + c]) / (x[j + 1] - x[j]);
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t pchip_edge(scalar_t h0, scalar_t h1, scalar_t m0, scalar_t m1) {
    scalar_t d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if (d_sign(d) != d_sign(m0)) return scalar_t(0);
    if (d_sign(m0) != d_sign(m1) && d_abs(d) > 3 * d_abs(m0)) return 3 * m0;
    return d;
}

template <typename scalar_t>
__global__ void pchip_deriv_kernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ y,
                                   scalar_t* __restrict__ d, int64_t n, int64_t m) {
    GRID_LOOP(e, n * m) {
        const int64_t k = e / m, c = e % m;
        if (n == 2) { d[e] = slope(x, y, m, 0, c); continue; }
        if (k == 0) {
            d[e] = pchip_edge(x[1] - x[0], x[2] - x[1], slope(x, y, m, 0, c), slope(x, y, m, 1, c));
        } else if (k == n - 1) {
            d[e] = pchip_edge(x[n - 1] - x[n - 2], x[n - 2] - x[n - 3],
                              slope(x, y, m, n - 2, c), slope(x, y, m, n - 3, c));
        } else {
            const scalar_t h0 = x[k] - x[k - 1], h1 = x[k + 1] - x[k];
            const scalar_t m0 = slope(x, y, m, k - 1, c), m1 = slope(x, y, m, k, c);
            if (d_sign(m1) != d_sign(m0) || m1 == scalar_t(0) || m0 == scalar_t(0)) { d[e] = 0; continue; }
            const scalar_t w1 = 2 * h1 + h0, w2 = h1 + 2 * h0;
            d[e] = (w1 + w2) / (w1 / m0 + w2 / m1);
        }
    }
}

// Akima extended slopes m[0..n+2] (two ghost slopes on each side)
template <typename scalar_t>
__device__ __forceinline__ scalar_t akima_m(const scalar_t* x, const scalar_t* y, int64_t n, int64_t m,
                                            int64_t e, int64_t c) {
    if (e >= 2 && e <= n) return slope(x, y, m, e - 2, c);
    if (e <= 1) {
        const scalar_t a = slope(x, y, m, 0, c);
        const scalar_t m1 = 2 * a - slope(x, y, m, 1, c);
        return e == 1 ? m1 : 2 * m1 - a;
    }
    const scalar_t a = slope(x, y, m, n - 2, c);
    const scalar_t m_2 = 2 * a - slope(x, y, m, n - 3, c);
    return e == n + 1 ? m_2 : 2 * m_2 - a;
}

template <typename scalar_t>
__global__ void akima_f12_kernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ y,
                                 scalar_t* __restrict__ f12, int64_t n, int64_t m) {
    GRID_LOOP(e, n * m) {
        const int64_t k = e / m, c = e % m;
        const scalar_t mk0 = akima_m(x, y, n, m, k, c), mk1 = akima_m(x, y, n, m, k + 1, c);
        const scalar_t mk2 = akima_m(x, y, n, m, k + 2, c), mk3 = akima_m(x, y, n, m, k + 3, c);
        f12[e] = d_abs(mk3 - mk2) + d_abs(mk1 - mk0);
    }
}

template <typename scalar_t>
__global__ void akima_deriv_kernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ y,
                                   const scalar_t* __restrict__ fmax, scalar_t* __restrict__ d,
                                   int64_t n, int64_t m) {
    const scalar_t thr = scalar_t(1e-9) * fmax[0];
    GRID_LOOP(e, n * m) {
        const int64_t k = e / m, c = e % m;
        if (n == 2) { d[e] = slope(x, y, m, 0, c); continue; }
        const scalar_t mk0 = akima_m(x, y, n, m, k, c), mk1 = akima_m(x, y, n, m, k + 1, c);
        const scalar_t mk2 = akima_m(x, y, n, m, k + 2, c), mk3 = akima_m(x, y, n, m, k + 3, c);
        const scalar_t f1 = d_abs(mk3 - mk2), f2 = d_abs(mk1 - mk0), f12 = f1 + f2;
        d[e] = f12 > thr ? (f1 * mk1 + f2 * mk2) / f12 : scalar_t(0.5) * (mk3 + mk0);
    }
}

// Not-a-knot cubic spline: the system is tridiagonal, so solve it with the Thomas
// algorithm, one thread per column of y (O(n) instead of a dense O(n^3) solve).
template <typename scalar_t>
__device__ __forceinline__ void cusp_row(const scalar_t* x, const scalar_t* y, int64_t n, int64_t m,
                                         int64_t i, int64_t c,
                                         scalar_t& a, scalar_t& b, scalar_t& u, scalar_t& r) {
    #define DX(j) (x[(j) + 1] - x[(j)])
    #define SL(j) slope(x, y, m, (j), c)
    a = 0; u = 0;
    if (n == 3) {
        if (i == 0)      { b = 1; u = 1; r = 2 * SL(0); }
        else if (i == 1) { a = DX(1); b = 2 * (DX(0) + DX(1)); u = DX(0); r = 3 * (DX(0) * SL(1) + DX(1) * SL(0)); }
        else             { a = 1; b = 1; r = 2 * SL(1); }
        return;
    }
    if (i == 0) {
        const scalar_t dd = x[2] - x[0];
        b = DX(1); u = dd;
        r = ((DX(0) + 2 * dd) * DX(1) * SL(0) + DX(0) * DX(0) * SL(1)) / dd;
    } else if (i == n - 1) {
        const scalar_t dd = x[n - 1] - x[n - 3];
        a = dd; b = DX(n - 3);
        r = (DX(n - 2) * DX(n - 2) * SL(n - 3) + (2 * dd + DX(n - 2)) * DX(n - 3) * SL(n - 2)) / dd;
    } else {
        a = DX(i); b = 2 * (DX(i - 1) + DX(i)); u = DX(i - 1);
        r = 3 * (DX(i) * SL(i - 1) + DX(i - 1) * SL(i));
    }
    #undef DX
    #undef SL
}

template <typename scalar_t>
__global__ void cusp_deriv_kernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ y,
                                  scalar_t* __restrict__ cp, scalar_t* __restrict__ d, int64_t n, int64_t m) {
    GRID_LOOP(c, m) {
        if (n == 2) { const scalar_t s = slope(x, y, m, 0, c); d[c] = s; d[m + c] = s; continue; }
        scalar_t a, b, u, r;
        cusp_row(x, y, n, m, 0, c, a, b, u, r);
        scalar_t cprev = u / b, dprev = r / b;
        cp[c] = cprev; d[c] = dprev;
        for (int64_t i = 1; i < n; ++i) {
            cusp_row(x, y, n, m, i, c, a, b, u, r);
            const scalar_t den = b - a * cprev;
            cprev = u / den; dprev = (r - a * dprev) / den;
            cp[i * m + c] = cprev; d[i * m + c] = dprev;
        }
        for (int64_t i = n - 2; i >= 0; --i) d[i * m + c] -= cp[i * m + c] * d[(i + 1) * m + c];
    }
}

torch::Tensor polynomials_fused(torch::Tensor x, int64_t deg, int64_t kind) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(deg >= 0, "deg must be >= 0");
    const c10::cuda::CUDAGuard guard(x.device());
    x = x.reshape(-1).contiguous();
    const int64_t n = x.numel();
    auto out = at::empty({n, deg + 1}, x.options());
    if (n == 0) return out;
    const int threads = 256;
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "poly_kernel", [&] {
        poly_kernel<scalar_t><<<grid_for(n, threads), threads, 0, stream>>>(
            x.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), n, (int)deg, (int)kind);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor poly_derivatives_fused(torch::Tensor x, int64_t deg, int64_t kind) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(deg >= 0, "deg must be >= 0");
    const c10::cuda::CUDAGuard guard(x.device());
    x = x.reshape(-1).contiguous();
    const int64_t n = x.numel();
    auto out = at::empty({n, deg + 1}, x.options());
    if (n == 0) return out;
    const int threads = 256;
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "poly_deriv_kernel", [&] {
        poly_deriv_kernel<scalar_t><<<grid_for(n, threads), threads, 0, stream>>>(
            x.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), n, (int)deg, (int)kind);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Least-squares fit U_c = argmin ||H U_c - U_t||, H = P(quad): basis kernel + cuSOLVER QR +
// triangular solve (R is upper triangular, so no general LU solve is needed).
torch::Tensor poly_fit_fused(torch::Tensor quad, torch::Tensor U_t, int64_t deg, int64_t kind) {
    TORCH_CHECK(U_t.is_cuda() && U_t.dim() == 2, "U_t must be a 2D CUDA tensor");
    const c10::cuda::CUDAGuard guard(U_t.device());
    auto H = polynomials_fused(quad.to(U_t.options()), deg, kind);        // (N, deg+1)
    TORCH_CHECK(H.size(0) == U_t.size(0), "len(quad) must equal U_t.shape[0]");
    auto qr = at::linalg_qr(H, "reduced");
    auto Q = std::get<0>(qr), R = std::get<1>(qr);
    return at::linalg_solve_triangular(R, at::matmul(Q.t(), U_t), /*upper=*/true);
}

torch::Tensor poly_eval_fused(torch::Tensor quad, torch::Tensor U_c, int64_t kind) {
    TORCH_CHECK(U_c.is_cuda() && U_c.dim() == 2, "U_c must be a 2D CUDA tensor");
    const c10::cuda::CUDAGuard guard(U_c.device());
    auto x = quad.to(U_c.options()).reshape(-1).contiguous();
    U_c = U_c.contiguous();
    const int64_t nq = x.numel(), m = U_c.size(1), deg = U_c.size(0) - 1;
    auto out = at::empty({nq, m}, U_c.options());
    if (nq * m == 0) return out;
    const int threads = 256;
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, U_c.scalar_type(), "poly_eval_kernel", [&] {
        poly_eval_kernel<scalar_t><<<grid_for(nq * m, threads), threads, 0, stream>>>(
            x.data_ptr<scalar_t>(), U_c.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), nq, m, (int)deg, (int)kind);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor hermite_eval_fused(torch::Tensor xs, torch::Tensor y, torch::Tensor d,
                                 torch::Tensor xq, bool extrapolate) {
    const c10::cuda::CUDAGuard guard(xs.device());
    xs = xs.contiguous(); y = y.contiguous(); d = d.contiguous(); xq = xq.reshape(-1).contiguous();
    const int64_t n = xs.numel(), m = y.size(1), nq = xq.numel();
    auto out = at::empty({nq, m}, y.options());
    if (nq * m == 0) return out;
    const int threads = 256;
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, y.scalar_type(), "hermite_eval_kernel", [&] {
        hermite_eval_kernel<scalar_t><<<grid_for(nq * m, threads), threads, 0, stream>>>(
            xs.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), d.data_ptr<scalar_t>(), n, m,
            xq.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), nq, extrapolate);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// kind: 0 = pchip, 1 = akima, 2 = not-a-knot cubic spline
torch::Tensor spline_derivatives_fused(torch::Tensor x, torch::Tensor y, int64_t kind) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda() && y.dim() == 2, "x, y must be CUDA tensors, y 2D");
    const c10::cuda::CUDAGuard guard(y.device());
    x = x.contiguous(); y = y.contiguous();
    const int64_t n = x.numel(), m = y.size(1);
    TORCH_CHECK(n >= 2 && y.size(0) == n, "need at least 2 points and y.shape[0] == len(x)");
    auto d = at::empty_like(y);
    if (m == 0) return d;
    const int threads = 256;
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(y.scalar_type(), "spline_derivatives", [&] {
        const scalar_t* xp = x.data_ptr<scalar_t>();
        const scalar_t* yp = y.data_ptr<scalar_t>();
        scalar_t* dp = d.data_ptr<scalar_t>();
        if (kind == 0) {
            pchip_deriv_kernel<scalar_t><<<grid_for(n * m, threads), threads, 0, stream>>>(xp, yp, dp, n, m);
        } else if (kind == 1) {
            if (n == 2) {
                pchip_deriv_kernel<scalar_t><<<grid_for(n * m, threads), threads, 0, stream>>>(xp, yp, dp, n, m);
            } else {
                auto f12 = at::empty_like(y);
                akima_f12_kernel<scalar_t><<<grid_for(n * m, threads), threads, 0, stream>>>(
                    xp, yp, f12.data_ptr<scalar_t>(), n, m);
                auto fmax = at::amax(f12);   // stays on device, no sync
                akima_deriv_kernel<scalar_t><<<grid_for(n * m, threads), threads, 0, stream>>>(
                    xp, yp, fmax.data_ptr<scalar_t>(), dp, n, m);
            }
        } else {
            auto cp = at::empty_like(y);
            cusp_deriv_kernel<scalar_t><<<grid_for(m, 128), 128, 0, stream>>>(
                xp, yp, cp.data_ptr<scalar_t>(), dp, n, m);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return d;
}
"""

_POLY_CPP_SRC = """
torch::Tensor polynomials_fused(torch::Tensor x, int64_t deg, int64_t kind);
torch::Tensor hermite_eval_fused(torch::Tensor xs, torch::Tensor y, torch::Tensor d, torch::Tensor xq, bool extrapolate);
torch::Tensor spline_derivatives_fused(torch::Tensor x, torch::Tensor y, int64_t kind);
torch::Tensor poly_fit_fused(torch::Tensor quad, torch::Tensor U_t, int64_t deg, int64_t kind);
torch::Tensor poly_eval_fused(torch::Tensor quad, torch::Tensor U_c, int64_t kind);
torch::Tensor poly_derivatives_fused(torch::Tensor x, int64_t deg, int64_t kind);
"""

_POLY_HERM, _POLY_CHEB, _POLY_LAGU = 0, 1, 2
_SPLINE_PCHIP, _SPLINE_AKIMA, _SPLINE_CUSP = 0, 1, 2


def _get_poly_ext():
    global _poly_ext
    if _poly_ext is None:
        from torch.utils.cpp_extension import load_inline
        _poly_ext = load_inline(
            name="tenq_poly_cuda",
            cpp_sources=_POLY_CPP_SRC,
            cuda_sources=_POLY_CUDA_SRC,
            functions=["polynomials_fused", "hermite_eval_fused", "spline_derivatives_fused",
                       "poly_fit_fused", "poly_eval_fused", "poly_derivatives_fused"],
            verbose=False,
        )
    return _poly_ext


def hermite_polynomials_cuda(x: torch.Tensor, deg: int) -> torch.Tensor:
    """
    CUDA version of hermite_polynomials (same arguments and output).

    One thread per sample runs the recurrence in registers; a single kernel
    instead of one launch per degree. Not differentiable.
    Falls back to hermite_polynomials for non-CUDA or non-float32/64 tensors.

    :param x: torch.Tensor, input values
    :param deg: int, highest degree of Hermite polynomials
    :return: torch.Tensor of shape (len(x), deg+1), each column is H_n(x)
    """
    if not _cuda_float(x):
        return hermite_polynomials(x, deg)
    return _get_poly_ext().polynomials_fused(x, int(deg), _POLY_HERM)


def chebyshev_polynomials_cuda(x: torch.Tensor, deg: int) -> torch.Tensor:
    """
    CUDA version of chebyshev_polynomials (same arguments and output).

    One thread per sample runs the recurrence in registers. Not differentiable.
    Falls back to chebyshev_polynomials for non-CUDA or non-float32/64 tensors.

    :param x: torch.Tensor, input values
    :param deg: int, highest degree of Chebyshev polynomials
    :return: torch.Tensor of shape (len(x), deg+1), each column is T_n(x)
    """
    if not _cuda_float(x):
        return chebyshev_polynomials(x, deg)
    return _get_poly_ext().polynomials_fused(x, int(deg), _POLY_CHEB)


def laguerre_polynomials_cuda(x: torch.Tensor, deg: int) -> torch.Tensor:
    """
    CUDA version of laguerre_polynomials (same arguments and output).

    One thread per sample runs the recurrence in registers. Not differentiable.
    Falls back to laguerre_polynomials for non-CUDA or non-float32/64 tensors.

    :param x: torch.Tensor, input values
    :param deg: int, highest degree of Laguerre polynomials
    :return: torch.Tensor of shape (len(x), deg+1), each column is L_n(x)
    """
    if not _cuda_float(x):
        return laguerre_polynomials(x, deg)
    return _get_poly_ext().polynomials_fused(x, int(deg), _POLY_LAGU)


class _CudaHermiteMixin:
    """
    Replaces CubicHermiteSpline.forward with one CUDA kernel (binary search +
    cubic evaluation per query/column) when the buffers are on CUDA.
    fp16/bf16 buffers are read and written as is, with the math done in float32.
    Derivatives for fp16/bf16 are fitted in float32 by CubicHermiteSpline.__init__.
    """
    _SPLINE_KIND = None

    @classmethod
    def _cuda_derivatives(cls, x: torch.Tensor, y: torch.Tensor):
        if _cuda_float(x, y):
            return _get_poly_ext().spline_derivatives_fused(x, y, cls._SPLINE_KIND)
        return None

    def forward(self, x_new) -> torch.Tensor:
        if not _cuda_float(self.y, half=True):
            return super().forward(x_new)
        x_new = torch.as_tensor(x_new).to(dtype=self.x.dtype, device=self.x.device).reshape(-1)
        y_new = _get_poly_ext().hermite_eval_fused(self.x, self.y, self.d, x_new, bool(self.extrapolate))
        return y_new.reshape((-1,) + self.value_shape)


class PchipInterpolatorCuda(_CudaHermiteMixin, PchipInterpolator):
    """
    CUDA version of PchipInterpolator (same arguments and output).
    Derivatives: one thread per (knot, column). Evaluation: see _CudaHermiteMixin.
    """
    _SPLINE_KIND = _SPLINE_PCHIP

    @staticmethod
    def _find_derivatives(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        d = PchipInterpolatorCuda._cuda_derivatives(x, y)
        return PchipInterpolator._find_derivatives(x, y) if d is None else d


class Akima1DInterpolatorCuda(_CudaHermiteMixin, Akima1DInterpolator):
    """
    CUDA version of Akima1DInterpolator (same arguments and output).
    Derivatives: two kernels (|slope diff| sums, then weights; the global max
    stays on device). Evaluation: see _CudaHermiteMixin.
    """
    _SPLINE_KIND = _SPLINE_AKIMA

    @staticmethod
    def _find_derivatives(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        d = Akima1DInterpolatorCuda._cuda_derivatives(x, y)
        return Akima1DInterpolator._find_derivatives(x, y) if d is None else d


class CubicSplineCuda(_CudaHermiteMixin, CubicSpline):
    """
    CUDA version of CubicSpline (not-a-knot, same arguments and output).
    The derivative system is tridiagonal, so it is solved with the Thomas
    algorithm (one thread per column of y, O(n)) instead of building a dense
    n x n matrix for torch.linalg.solve (O(n^2) memory, O(n^3) time).
    Evaluation: see _CudaHermiteMixin.
    """
    _SPLINE_KIND = _SPLINE_CUSP

    @staticmethod
    def _find_derivatives(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        d = CubicSplineCuda._cuda_derivatives(x, y)
        return CubicSpline._find_derivatives(x, y) if d is None else d


# CUDA polynomial fit function dictionaries (same keys as util.POLYFIT / POLYFIT_COMBINED)
POLYFIT_CUDA = {"cheb": chebyshev_polynomials_cuda,
                "herm": hermite_polynomials_cuda,
                "lagu": laguerre_polynomials_cuda,
                "none": None}

POLYFIT_COMBINED_CUDA = {"pchip": PchipInterpolatorCuda,
                         "cusp": CubicSplineCuda,
                         "akima": Akima1DInterpolatorCuda}

_POLY_KIND = {"herm": _POLY_HERM, "cheb": _POLY_CHEB, "lagu": _POLY_LAGU}


def construction_polynomial_cuda(U_t: torch.Tensor,
                                 poly: str,
                                 deg: int,
                                 quad,
                                 dtype: torch.dtype = DTYPE):
    """
    CUDA version of construction_polynomial (same arguments and output).

    "cheb"/"herm"/"lagu": basis matrix from the polynomial kernel, then QR and a
    triangular solve, all in one C++ call on the GPU (quad is moved to U_t's
    device and dtype first). Spline keys use the *Cuda interpolator classes.
    Falls back to construction_polynomial for non-CUDA or non-float32/64 U_t.

    :param U_t: torch.Tensor, (N, r)
    :param poly: str, polynomial name
    :param deg: int, degree of polynomial
    :param quad: torch.Tensor, (N,) coordinates
    :return: U_c: torch.Tensor (deg+1, r), or a spline module for spline keys
    """
    if poly in POLYVAL and poly in _POLY_KIND and _cuda_float(U_t):
        quad = torch.as_tensor(quad)
        U_c = _get_poly_ext().poly_fit_fused(quad, U_t, int(deg), _POLY_KIND[poly])
        return U_c.to(dtype=dtype, device=U_t.device)
    if poly in POLYFIT_COMBINED_CUDA and isinstance(U_t, torch.Tensor) and U_t.is_cuda:
        return POLYFIT_COMBINED_CUDA[poly](quad, U_t.to(dtype), axis=0)
    return construction_polynomial(U_t, poly, deg, quad, dtype)


class _PolyEvalFunction(torch.autograd.Function):
    """
    U_t = P(x) @ U_c with the evaluation kernel. Backward:
      dU_c = P(x)^T G          (basis kernel + GEMM)
      dx   = sum_k P'_k(x) (G U_c^T)[:, k]   (derivative kernel + GEMM)
    x is 1D and already in U_c's dtype.
    """

    @staticmethod
    def forward(ctx, x, U_c, kind):
        ctx.save_for_backward(x, U_c)
        ctx.kind = kind
        return _get_poly_ext().poly_eval_fused(x, U_c, kind)

    @staticmethod
    def backward(ctx, grad):
        x, U_c = ctx.saved_tensors
        need_x, need_c = ctx.needs_input_grad[:2]
        deg = U_c.shape[0] - 1
        grad = grad.to(U_c.dtype)
        g_x = g_c = None
        if need_c:
            g_c = _get_poly_ext().polynomials_fused(x, deg, ctx.kind).t() @ grad
        if need_x:
            dP = _get_poly_ext().poly_derivatives_fused(x, deg, ctx.kind)
            g_x = (dP * (grad @ U_c.t())).sum(dim=1)
        return g_x, g_c, None


def reconstruction_polynomial_cuda(U_c,
                                   poly: str,
                                   quad,
                                   dtype: torch.dtype = DTYPE) -> torch.Tensor:
    """
    CUDA version of reconstruction_polynomial (same arguments and output).

    "cheb"/"herm"/"lagu": one kernel evaluates U_t = H @ U_c directly, one
    thread per (point, column), without building H. Accepts float32/64 and
    float16/bfloat16 (math in float32). Differentiable w.r.t. U_c and quad
    (backward uses the basis and derivative kernels). Spline keys call the
    spline module (a *Cuda class evaluates with its kernel).
    Falls back to reconstruction_polynomial for non-CUDA or non-float U_c.

    :param U_c: torch.Tensor (deg+1, r), or a spline module
    :param poly: str, polynomial name
    :param quad: torch.Tensor, (N,) coordinates
    :return: U_t: torch.Tensor (N, r)
    """
    if poly in POLYVAL and poly in _POLY_KIND and _cuda_float(U_c, half=True):
        x = torch.as_tensor(quad).to(dtype=U_c.dtype, device=U_c.device).reshape(-1)
        kind = _POLY_KIND[poly]
        if torch.is_grad_enabled() and (U_c.requires_grad or x.requires_grad):
            U_t = _PolyEvalFunction.apply(x, U_c, kind)
        else:
            U_t = _get_poly_ext().poly_eval_fused(x, U_c.contiguous(), kind)
        return U_t.to(dtype=dtype)
    return reconstruction_polynomial(U_c, poly, quad, dtype)
