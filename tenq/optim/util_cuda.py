import torch
from .util import kron_concatenate, t_m_m_with_kron_prod_HTD

########################################
#               kron prod              #
########################################

_kron_ext = None

_KRON_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/OpMathType.h>

template <typename T>
__device__ __forceinline__ T warp_sum(T v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

static inline int grid_for(int64_t n, int threads) {
    return (int)std::max<int64_t>(1, std::min<int64_t>((n + threads - 1) / threads, 65535LL * 32));
}

#define GRID_LOOP(i, n) \
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < (n); i += (int64_t)gridDim.x * blockDim.x)

// ---------------- kron_concatenate: prod[p, i*kr + j] = U_l[p, i] * U_r[p, j] ----------------

template <typename scalar_t>
__global__ void kron_concat_kernel(const scalar_t* __restrict__ Ul, const scalar_t* __restrict__ Ur,
                                   scalar_t* __restrict__ out, int64_t n, int kl, int kr) {
    using acc_t = at::opmath_type<scalar_t>;
    const int kk = kl * kr;
    GRID_LOOP(e, n * kk) {
        const int64_t p = e / kk;
        const int r = (int)(e % kk);
        out[e] = static_cast<scalar_t>(static_cast<acc_t>(Ul[p * kl + r / kr]) * static_cast<acc_t>(Ur[p * kr + r % kr]));
    }
}

// dU_l[p, i] = sum_j G[p, i*kr + j] U_r[p, j]   (one thread per output, no atomics)
template <typename scalar_t>
__global__ void kron_concat_bwd_l_kernel(const scalar_t* __restrict__ G, const scalar_t* __restrict__ Ur,
                                         scalar_t* __restrict__ gUl, int64_t n, int kl, int kr) {
    const int kk = kl * kr;
    GRID_LOOP(e, n * kl) {
        const int64_t p = e / kl;
        const int i = (int)(e % kl);
        const scalar_t* g = G + p * kk + i * kr;
        const scalar_t* ur = Ur + p * kr;
        at::opmath_type<scalar_t> acc = 0;
        for (int j = 0; j < kr; ++j) acc += static_cast<at::opmath_type<scalar_t>>(g[j]) * static_cast<at::opmath_type<scalar_t>>(ur[j]);
        gUl[e] = static_cast<scalar_t>(acc);
    }
}

// dU_r[p, j] = sum_i G[p, i*kr + j] U_l[p, i]
template <typename scalar_t>
__global__ void kron_concat_bwd_r_kernel(const scalar_t* __restrict__ G, const scalar_t* __restrict__ Ul,
                                         scalar_t* __restrict__ gUr, int64_t n, int kl, int kr) {
    const int kk = kl * kr;
    GRID_LOOP(e, n * kr) {
        const int64_t p = e / kr;
        const int j = (int)(e % kr);
        const scalar_t* g = G + p * kk + j;
        const scalar_t* ul = Ul + p * kl;
        at::opmath_type<scalar_t> acc = 0;
        for (int i = 0; i < kl; ++i) acc += static_cast<at::opmath_type<scalar_t>>(g[i * kr]) * static_cast<at::opmath_type<scalar_t>>(ul[i]);
        gUr[e] = static_cast<scalar_t>(acc);
    }
}

// ---------------- t_m_m_with_kron_prod_HTD ----------------
// One warp per index entry p (batch = idx / (nl*nr), a = (idx % nlnr) / nr, x = idx % nr):
//   k[e]   = U_l[a, i] U_r[x, j]                  (e = i*kr + j)
//   values[p % v0, p / v0] += sum_e k[e] B[e, batch]
//   kron_out[p, :] = k                             (only for p < m)
// B is passed transposed (BT = B^T, shape k0 x kk) so the warp reads it contiguously.
template <typename scalar_t>
__global__ void tmm_kron_kernel(const int64_t* __restrict__ index, int64_t n,
                                const scalar_t* __restrict__ BT, const scalar_t* __restrict__ Ul,
                                const scalar_t* __restrict__ Ur, scalar_t* __restrict__ vals,
                                int64_t v0, int64_t v1, scalar_t* __restrict__ kron_out, int64_t m,
                                int64_t nr, int64_t nlnr, int kl, int kr) {
    using acc_t = at::opmath_type<scalar_t>;
    const int lane = threadIdx.x & 31;
    const int kk = kl * kr;
    const int64_t nwarps = ((int64_t)gridDim.x * blockDim.x) >> 5;
    for (int64_t p = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; p < n; p += nwarps) {
        const int64_t idx = index[p];
        const int64_t batch = idx / nlnr, rem = idx % nlnr;
        const scalar_t* ul = Ul + (rem / nr) * kl;
        const scalar_t* ur = Ur + (rem % nr) * kr;
        const scalar_t* b = BT + batch * kk;
        const bool write_k = p < m;
        acc_t acc = 0;
        for (int e = lane; e < kk; e += 32) {
            const acc_t k = static_cast<acc_t>(ul[e / kr]) * static_cast<acc_t>(ur[e % kr]);
            acc += k * static_cast<acc_t>(b[e]);
            if (write_k) kron_out[p * kk + e] = static_cast<scalar_t>(k);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            scalar_t* v = vals + (p % v0) * v1 + p / v0;
            *v = static_cast<scalar_t>(static_cast<acc_t>(*v) + acc);
        }
    }
}

// Backward, one warp per p. gv = dvalues at p's position, gk = dkron_out[p, :] (p < m).
//   dBT[batch, e] += gv k[e]
//   dU_l[a, i]    += sum_j (gv BT[batch, i*kr+j] + gk[i*kr+j]) U_r[x, j]
//   dU_r[x, j]    += sum_i (gv BT[batch, i*kr+j] + gk[i*kr+j]) U_l[a, i]
// dBT is accumulated per block in shared memory when it fits, then flushed once.
// Gradients are accumulated in acc_t (float for fp16/bf16) buffers; the host casts them back.
template <typename scalar_t>
__global__ void tmm_kron_backward_kernel(const int64_t* __restrict__ index, int64_t n,
                                         const scalar_t* __restrict__ BT, const scalar_t* __restrict__ Ul,
                                         const scalar_t* __restrict__ Ur,
                                         const scalar_t* __restrict__ GV, int64_t v0, int64_t gs0, int64_t gs1,
                                         const scalar_t* __restrict__ GK, int64_t m,
                                         at::opmath_type<scalar_t>* __restrict__ gBT,
                                         at::opmath_type<scalar_t>* __restrict__ gUl,
                                         at::opmath_type<scalar_t>* __restrict__ gUr,
                                         int64_t nr, int64_t nlnr, int kl, int kr, int64_t nB, bool smem_gB) {
    using acc_t = at::opmath_type<scalar_t>;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    acc_t* sB = reinterpret_cast<acc_t*>(smem_raw);
    const int lane = threadIdx.x & 31;
    const int kk = kl * kr;
    if (gBT != nullptr && smem_gB) {
        for (int64_t e = threadIdx.x; e < nB; e += blockDim.x) sB[e] = 0;
        __syncthreads();
    }
    acc_t* accB = smem_gB ? sB : gBT;
    const int64_t nwarps = ((int64_t)gridDim.x * blockDim.x) >> 5;
    for (int64_t p = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; p < n; p += nwarps) {
        const acc_t gv = GV != nullptr ? static_cast<acc_t>(GV[(p % v0) * gs0 + (p / v0) * gs1]) : acc_t(0);
        const scalar_t* gk = (GK != nullptr && p < m) ? GK + p * kk : nullptr;
        if (gv == acc_t(0) && gk == nullptr) continue;
        const int64_t idx = index[p];
        const int64_t batch = idx / nlnr, rem = idx % nlnr, a = rem / nr, x = rem % nr;
        const scalar_t* ul = Ul + a * kl;
        const scalar_t* ur = Ur + x * kr;
        const scalar_t* b = BT + batch * kk;
        if (gBT != nullptr && gv != acc_t(0))
            for (int e = lane; e < kk; e += 32)
                atomicAdd(accB + batch * kk + e, gv * static_cast<acc_t>(ul[e / kr]) * static_cast<acc_t>(ur[e % kr]));
        if (gUl != nullptr)
            for (int i = lane; i < kl; i += 32) {
                acc_t acc = 0;
                for (int j = 0; j < kr; ++j) {
                    const int e = i * kr + j;
                    acc += (gv * static_cast<acc_t>(b[e]) + (gk ? static_cast<acc_t>(gk[e]) : acc_t(0))) * static_cast<acc_t>(ur[j]);
                }
                atomicAdd(gUl + a * kl + i, acc);
            }
        if (gUr != nullptr)
            for (int j = lane; j < kr; j += 32) {
                acc_t acc = 0;
                for (int i = 0; i < kl; ++i) {
                    const int e = i * kr + j;
                    acc += (gv * static_cast<acc_t>(b[e]) + (gk ? static_cast<acc_t>(gk[e]) : acc_t(0))) * static_cast<acc_t>(ul[i]);
                }
                atomicAdd(gUr + x * kr + j, acc);
            }
    }
    if (gBT != nullptr && smem_gB) {
        __syncthreads();
        for (int64_t e = threadIdx.x; e < nB; e += blockDim.x)
            if (sB[e] != acc_t(0)) atomicAdd(gBT + e, sB[e]);
    }
}

// ---------------- host functions ----------------

torch::Tensor kron_concat_fused(torch::Tensor Ul, torch::Tensor Ur) {
    TORCH_CHECK(Ul.is_cuda() && Ul.dim() == 2 && Ur.dim() == 2, "U_l, U_r must be 2D CUDA tensors");
    TORCH_CHECK(Ul.size(0) == Ur.size(0), "left and right factor should have the same shape[0]");
    const c10::cuda::CUDAGuard guard(Ul.device());
    Ul = Ul.contiguous(); Ur = Ur.contiguous();
    const int64_t n = Ul.size(0);
    const int kl = Ul.size(1), kr = Ur.size(1);
    auto out = at::empty({n, (int64_t)kl * kr}, Ul.options());
    if (out.numel() == 0) return out;
    const int threads = 256;
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, Ul.scalar_type(), "kron_concat_kernel", [&] {
        kron_concat_kernel<scalar_t><<<grid_for(out.numel(), threads), threads, 0, stream>>>(
            Ul.data_ptr<scalar_t>(), Ur.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), n, kl, kr);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> kron_concat_backward(torch::Tensor G, torch::Tensor Ul, torch::Tensor Ur,
                                                bool need_l, bool need_r) {
    const c10::cuda::CUDAGuard guard(G.device());
    G = G.contiguous(); Ul = Ul.contiguous(); Ur = Ur.contiguous();
    const int64_t n = Ul.size(0);
    const int kl = Ul.size(1), kr = Ur.size(1);
    torch::Tensor gUl, gUr;
    const int threads = 256;
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, Ul.scalar_type(), "kron_concat_backward", [&] {
        if (need_l) {
            gUl = at::empty_like(Ul);
            if (gUl.numel() > 0)
                kron_concat_bwd_l_kernel<scalar_t><<<grid_for(gUl.numel(), threads), threads, 0, stream>>>(
                    G.data_ptr<scalar_t>(), Ur.data_ptr<scalar_t>(), gUl.data_ptr<scalar_t>(), n, kl, kr);
        }
        if (need_r) {
            gUr = at::empty_like(Ur);
            if (gUr.numel() > 0)
                kron_concat_bwd_r_kernel<scalar_t><<<grid_for(gUr.numel(), threads), threads, 0, stream>>>(
                    G.data_ptr<scalar_t>(), Ul.data_ptr<scalar_t>(), gUr.data_ptr<scalar_t>(), n, kl, kr);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gUl, gUr};
}

// returns {values_out, kron_out}; values is not modified (out-of-place, like index_put)
std::vector<torch::Tensor> tmm_kron_fused(torch::Tensor index, torch::Tensor B, torch::Tensor Ul,
                                          torch::Tensor Ur, torch::Tensor values, torch::Tensor kron_prod) {
    TORCH_CHECK(values.is_cuda() && values.dim() == 2, "values must be a 2D CUDA tensor");
    TORCH_CHECK(B.dim() == 2 && kron_prod.dim() == 2, "B (matricised) and kron_prod must be 2D");
    const c10::cuda::CUDAGuard guard(values.device());
    const int64_t n = index.numel();
    TORCH_CHECK(n == values.numel(), "the size of index of values is different than the size of values");
    const int kl = Ul.size(1), kr = Ur.size(1);
    const int64_t kk = (int64_t)kl * kr;
    TORCH_CHECK(B.size(0) == kk, "B.shape[0] must equal U_l.shape[1] * U_r.shape[1]");
    TORCH_CHECK(kron_prod.size(1) == kk, "kron_prod.shape[1] must equal U_l.shape[1] * U_r.shape[1]");
    auto idx = index.reshape(-1).to(at::kLong).contiguous();
    auto BT = B.t().contiguous();                      // (k0, kk)
    Ul = Ul.contiguous(); Ur = Ur.contiguous();
    auto vals = values.contiguous().clone();
    const int64_t kpx = kron_prod.size(0), m = std::min(n, kpx);
    auto kron_out = at::empty({kpx, kk}, values.options());
    if (kpx > n) kron_out.slice(0, n).copy_(kron_prod.slice(0, n));
    if (n == 0) return {vals, kron_out};
    const int threads = 256;
    const int blocks = (int)std::min<int64_t>((n * 32 + threads - 1) / threads, 65535LL * 16);
    auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, vals.scalar_type(), "tmm_kron_kernel", [&] {
        tmm_kron_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            idx.data_ptr<int64_t>(), n, BT.data_ptr<scalar_t>(), Ul.data_ptr<scalar_t>(), Ur.data_ptr<scalar_t>(),
            vals.data_ptr<scalar_t>(), vals.size(0), vals.size(1), kron_out.data_ptr<scalar_t>(), m,
            Ur.size(0), Ul.size(0) * Ur.size(0), kl, kr);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {vals, kron_out};
}

// returns {dB (kk x k0), dU_l, dU_r}; undefined where not needed
std::vector<torch::Tensor> tmm_kron_backward(torch::Tensor index, torch::Tensor B, torch::Tensor Ul,
                                             torch::Tensor Ur, torch::Tensor GV, torch::Tensor GK,
                                             bool has_gv, bool has_gk,
                                             bool need_B, bool need_l, bool need_r) {
    const c10::cuda::CUDAGuard guard(B.device());
    auto idx = index.reshape(-1).to(at::kLong).contiguous();
    auto BT = B.t().contiguous();
    Ul = Ul.contiguous(); Ur = Ur.contiguous();
    if (has_gk) GK = GK.contiguous();
    torch::Tensor gBT, gUl, gUr;
    need_B = need_B && has_gv;                          // dB only comes from dvalues
    const auto acc_opts = B.options().dtype(at::toOpMathType(B.scalar_type()));
    if (need_B) gBT = at::zeros(BT.sizes(), acc_opts);
    if (need_l) gUl = at::zeros(Ul.sizes(), acc_opts);
    if (need_r) gUr = at::zeros(Ur.sizes(), acc_opts);
    const int64_t n = idx.numel();
    if (n > 0 && (need_B || need_l || need_r) && (has_gv || has_gk)) {
        const int kl = Ul.size(1), kr = Ur.size(1);
        const int64_t nB = BT.numel();
        const int threads = 256;
        const auto* prop = at::cuda::getCurrentDeviceProperties();
        const size_t smem = need_B ? (size_t)nB * gBT.element_size() : 0;
        const bool smem_gB = need_B && smem <= (size_t)prop->sharedMemPerBlockOptin;
        const int64_t want = (n * 32 + threads - 1) / threads;
        const int blocks = (int)std::max<int64_t>(1, std::min<int64_t>(want, (int64_t)prop->multiProcessorCount * 4));
        const int64_t m = has_gk ? std::min<int64_t>(n, GK.size(0)) : 0;
        auto stream = c10::cuda::getCurrentCUDAStream();
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, B.scalar_type(), "tmm_kron_backward_kernel", [&] {
            using acc_t = at::opmath_type<scalar_t>;
            if (smem_gB)
                C10_CUDA_CHECK(cudaFuncSetAttribute(tmm_kron_backward_kernel<scalar_t>,
                                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
            tmm_kron_backward_kernel<scalar_t><<<blocks, threads, smem_gB ? smem : 0, stream>>>(
                idx.data_ptr<int64_t>(), n, BT.data_ptr<scalar_t>(), Ul.data_ptr<scalar_t>(), Ur.data_ptr<scalar_t>(),
                has_gv ? GV.data_ptr<scalar_t>() : nullptr, has_gv ? GV.size(0) : 1,
                has_gv ? GV.stride(0) : 0, has_gv ? GV.stride(1) : 0,
                has_gk ? GK.data_ptr<scalar_t>() : nullptr, m,
                need_B ? gBT.data_ptr<acc_t>() : nullptr,
                need_l ? gUl.data_ptr<acc_t>() : nullptr,
                need_r ? gUr.data_ptr<acc_t>() : nullptr,
                Ur.size(0), Ul.size(0) * Ur.size(0), kl, kr, nB, smem_gB);
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    torch::Tensor gB;
    if (need_B) gB = gBT.t().to(B.scalar_type()).contiguous();
    if (need_l) gUl = gUl.to(Ul.scalar_type());
    if (need_r) gUr = gUr.to(Ur.scalar_type());
    return {gB, gUl, gUr};
}
"""

_KRON_CPP_SRC = """
torch::Tensor kron_concat_fused(torch::Tensor Ul, torch::Tensor Ur);
std::vector<torch::Tensor> kron_concat_backward(torch::Tensor G, torch::Tensor Ul, torch::Tensor Ur, bool need_l, bool need_r);
std::vector<torch::Tensor> tmm_kron_fused(torch::Tensor index, torch::Tensor B, torch::Tensor Ul, torch::Tensor Ur, torch::Tensor values, torch::Tensor kron_prod);
std::vector<torch::Tensor> tmm_kron_backward(torch::Tensor index, torch::Tensor B, torch::Tensor Ul, torch::Tensor Ur, torch::Tensor GV, torch::Tensor GK, bool has_gv, bool has_gk, bool need_B, bool need_l, bool need_r);
"""


def _get_kron_ext():
    global _kron_ext
    if _kron_ext is None:
        from torch.utils.cpp_extension import load_inline
        _kron_ext = load_inline(
            name="tenq_optim_kron_cuda",
            cpp_sources=_KRON_CPP_SRC,
            cuda_sources=_KRON_CUDA_SRC,
            functions=["kron_concat_fused", "kron_concat_backward", "tmm_kron_fused", "tmm_kron_backward"],
            verbose=False,
        )
    return _kron_ext


_FLOATS = (torch.float32, torch.float64, torch.float16, torch.bfloat16)


def _cuda_float(*ts) -> bool:
    return all(isinstance(t, torch.Tensor) and t.is_cuda and t.dtype in _FLOATS for t in ts)


def _common_dtype(*ts) -> torch.dtype:
    # mixed inputs (e.g. bf16 activations from autocast and fp32 buffers) are promoted, as torch would
    dt = ts[0].dtype
    for t in ts[1:]:
        dt = torch.promote_types(dt, t.dtype)
    return dt


def _needs_grad(*ts) -> bool:
    return torch.is_grad_enabled() and any(t.requires_grad for t in ts)


class _KronConcatFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, U_l, U_r):
        ctx.save_for_backward(U_l, U_r)
        return _get_kron_ext().kron_concat_fused(U_l, U_r)

    @staticmethod
    def backward(ctx, grad):
        U_l, U_r = ctx.saved_tensors
        need_l, need_r = ctx.needs_input_grad
        gUl, gUr = _get_kron_ext().kron_concat_backward(grad, U_l, U_r, need_l, need_r)
        return (gUl if need_l else None), (gUr if need_r else None)


def kron_concatenate_cuda(U_l: torch.Tensor, U_r: torch.Tensor) -> torch.Tensor:
    """
    CUDA version of kron_concatenate (same arguments and output).

    prod[p, i * k_r + j] = U_l[p, i] * U_r[p, j], one thread per output element.
    Differentiable: the backward is two CUDA kernels, one thread per element of
    dU_l / dU_r (row-local sums, no atomics).
    Accepts float32/64 and float16/bfloat16 (math in float32); mixed dtypes
    are promoted to a common one first.
    Falls back to kron_concatenate for non-CUDA or non-float tensors.

    :param U_l: Left input tensor (shape: n, k_l)
    :param U_r: Right input tensor (shape: n, k_r)
    :return: prod tensor (shape: n, k_l * k_r)
    """
    if not _cuda_float(U_l, U_r):
        return kron_concatenate(U_l, U_r)
    dt = _common_dtype(U_l, U_r)
    U_l, U_r = U_l.to(dt), U_r.to(dt)
    if _needs_grad(U_l, U_r):
        return _KronConcatFunction.apply(U_l, U_r)
    return _get_kron_ext().kron_concat_fused(U_l, U_r)


class _TMMKronFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, index, B, U_l, U_r, values, kron_prod):
        values_out, kron_out = _get_kron_ext().tmm_kron_fused(index, B, U_l, U_r, values, kron_prod)
        ctx.save_for_backward(index, B, U_l, U_r)
        ctx.n = index.numel()
        ctx.kron_shape = kron_prod.shape
        return values_out, kron_out

    @staticmethod
    def backward(ctx, g_values, g_kron):
        index, B, U_l, U_r = ctx.saved_tensors
        need_B, need_l, need_r, need_v, need_kp = ctx.needs_input_grad[1:6]
        has_gv, has_gk = g_values is not None, g_kron is not None
        gB = gUl = gUr = None
        if need_B or need_l or need_r:
            empty = B.new_empty(0)
            gB, gUl, gUr = _get_kron_ext().tmm_kron_backward(
                index, B, U_l, U_r,
                g_values if has_gv else empty, g_kron if has_gk else empty,
                has_gv, has_gk, need_B, need_l, need_r)
            if need_B and gB is None:          # no dvalues: dB is zero
                gB = torch.zeros_like(B)
        g_kp = None
        if need_kp:                            # rows >= n of kron_prod pass through unchanged
            g_kp = torch.zeros(ctx.kron_shape, dtype=B.dtype, device=B.device)
            if has_gk and ctx.kron_shape[0] > ctx.n:
                g_kp[ctx.n:] = g_kron[ctx.n:]
        return (None,
                gB if need_B else None,
                gUl if need_l else None,
                gUr if need_r else None,
                g_values if need_v else None,
                g_kp)


def t_m_m_with_kron_prod_HTD_cuda(index: torch.Tensor,
                                  B: torch.Tensor,
                                  U_l: torch.Tensor,
                                  U_r: torch.Tensor,
                                  values: torch.Tensor,
                                  kron_prod: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    CUDA version of t_m_m_with_kron_prod_HTD (same arguments and outputs).

    One fused kernel, one warp per index entry: builds the row of
    U_l[a] (x) U_r[x] in registers, contracts it with the matching column of the
    matricised B, adds the result into a copy of `values` (out-of-place, as
    index_put), and writes the same row into the returned kron_prod for the
    first min(n, kron_prod.shape[0]) entries. The (n, k_l * k_r) kron tensor of
    the original is never materialised.
    Differentiable w.r.t. B, U_l, U_r, values and kron_prod (backward is a CUDA
    kernel; dB is accumulated in shared memory when it fits).
    Indices must be non-negative and in range (not checked on the GPU).
    Pass a kron_prod with 0 rows when the kron rows are not needed: nothing is
    written then. Accepts float32/64 and float16/bfloat16 (math and gradient
    accumulation in float32); mixed dtypes are promoted to a common one first.
    Falls back to t_m_m_with_kron_prod_HTD for non-CUDA or non-float tensors.

    :param index: Tensor of indices (1D tensor, n entries, n == values.numel())
    :param B: matricised B (shape: k_l * k_r, k0)
    :param U_l: Left matrix (shape: n_l, k_l)
    :param U_r: Right matrix (shape: n_r, k_r)
    :param values: 2D Tensor (n_t, k), n_t * k == n
    :param kron_prod: 2D Tensor (rows, k_l * k_r)
    :return: (values, kron_prod)
    """
    if not (_cuda_float(B, U_l, U_r, values, kron_prod) and index.is_cuda):
        return t_m_m_with_kron_prod_HTD(index, B, U_l, U_r, values, kron_prod)
    dt = _common_dtype(B, U_l, U_r, values, kron_prod)
    B, U_l, U_r, values, kron_prod = (t.to(dt) for t in (B, U_l, U_r, values, kron_prod))
    if _needs_grad(B, U_l, U_r, values, kron_prod):
        return _TMMKronFunction.apply(index, B, U_l, U_r, values, kron_prod)
    values_out, kron_out = _get_kron_ext().tmm_kron_fused(index, B, U_l, U_r, values, kron_prod)
    return values_out, kron_out
