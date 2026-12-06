import os
from typing import Any, Callable

from typing_extensions import Union, Tuple, List, Any
import time
import psutil

import torch
from torch import nn


HARTREE2ICM = 219474.63

DTYPE_LIST = {"float16": torch.float16, "float32": torch.float32, "float64": torch.float64}

DTYPE = torch.float32
DEVICE = "cpu"
PRECISION = 8

torch.set_printoptions(precision=PRECISION)


def get_device():
    return DEVICE


def get_dtype():
    return DTYPE


def get_precision():
    return PRECISION


def get_dtype_list():
    return DTYPE_LIST


def set_dtype(dtype: str):
    global DTYPE
    DTYPE = DTYPE_LIST[dtype]


def set_device(device: str):
    global DEVICE
    DEVICE = device


def set_precision(precision: int):
    global PRECISION
    PRECISION = precision
    torch.set_printoptions(precision=PRECISION)


def get_HARTREE2ICM() -> float:
    return HARTREE2ICM


########################################
#          decorator function          #
########################################
def monitor(func):
    def process_memory():
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        return mem_info.rss

    def process_time():
        current = time.time()
        return current

    def wrapper(*args, **kwargs):
        mem_before = process_memory()
        start = process_time()
        result = func(*args, **kwargs)
        finish = process_time()
        mem_after = process_memory()
        print("{}:consumed memory: {}".format(
            func.__name__, mem_after - mem_before)
        )
        return result

    return wrapper


########################################
#             optimisation             #
########################################

def power_law(x, C, alpha):
    return C * torch.pow(x, alpha)


def inverse_power_law(y, C, alpha):
    return (y / C) ** (1 / alpha)


@torch.jit.script
def matricise(X_tensor: torch.Tensor) -> torch.Tensor:
    """
    Efficiently reshapes and assigns values from a 3D tensor `X_tensor` into a 2D matrix `X_mat`.

    :param X_tensor: Input tensor of shape (k0, k1, k2)
    :param X_mat: Output matrix of shape (k1 * k2, k0)
    :return: Updated X_mat with values from X_tensor
    """
    k0, k1, k2 = X_tensor.shape

    X_tensor = X_tensor.reshape(k0, k1 * k2).T

    return X_tensor


@torch.jit.script
def tensorise(X_mat: torch.Tensor, X_tensor: torch.Tensor) -> torch.Tensor:
    return X_mat.T.reshape(X_tensor.shape)


def nmode_matricize(tensor: torch.Tensor, modes: list) -> torch.Tensor:
    """
    Matricize (unfold) an N-dimensional tensor along multiple modes.

    :param tensor: N-dimensional input tensor.
    :param modes: List of dimensions to keep in the rows (0-based indexing).
    :return: Matricized tensor of shape (prod(shape[modes]), -1).
    """
    shape = tensor.shape  # Original shape
    num_dims = len(shape)  # Number of dimensions
    all_modes = set(range(num_dims))  # Set of all dimensions

    # Ensure modes are sorted to maintain order
    modes = sorted(int(m) for m in modes)

    # Compute new row and column shapes
    row_shape = [shape[m] for m in modes]  # Dimensions that stay as rows
    col_shape = [shape[m] for m in all_modes if m not in modes]  # Flatten remaining

    # Compute the final shape
    new_row_dim = torch.prod(torch.tensor(row_shape))  # Product of row dimensions
    new_col_dim = torch.prod(torch.tensor(col_shape))  # Product of column dimensions

    # Permute the tensor so that selected modes come first
    permute_order = modes + [m for m in all_modes if m not in modes]
    permuted_tensor = tensor.permute(permute_order)

    # Reshape into a 2D matrix
    matricized_tensor = permuted_tensor.reshape(new_row_dim.item(), new_col_dim.item())

    return matricized_tensor

########################################
#                  svd                 #
########################################


def svd(A_t: torch.Tensor, full_matrices=True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Calculate SVD of matrix A_t

    :param A_t: torch.Tensor
    :return: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], the U, E, V of A
    """
    return torch.linalg.svd(A_t, full_matrices=full_matrices)


def svd_random(A_t: torch.Tensor,
               r: int,
               p: int,
               full_matrices: bool = False,
               q: int = 0) \
        -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Randomized SVD (Halko, Martinsson & Tropp, 2011): A_t ≈ U @ diag(sigma) @ Vh

    :param A_t: torch.Tensor, (m, n) matrix
    :param r: int, target rank
    :param p: int, oversampling (typically 5-10)
    :param full_matrices: bool, passed to the small SVD
    :param q: int, number of power iterations (1-2 helps a lot when singular values decay slowly)
    :return: U (m, r), sigma (r,), Vh (r, n)
    """
    dtype = A_t.dtype
    device = A_t.device

    m, n = A_t.shape
    omega = torch.randn(n, int(r) + p, dtype=dtype, device=device)
    Q, _ = torch.linalg.qr(A_t @ omega)
    # power iterations, re-orthonormalised each step for numerical stability
    for _ in range(int(q)):
        Z, _ = torch.linalg.qr(A_t.T @ Q)
        Q, _ = torch.linalg.qr(A_t @ Z)
    B = Q.T @ A_t
    U_B, sigma, Vh = torch.linalg.svd(B, full_matrices=full_matrices)
    U = Q @ U_B[:, :int(r)]
    sigma = sigma[:int(r)]
    # torch returns V^H, so the top-r right singular vectors are its first r rows
    Vh = Vh[:int(r), :]
    return U, sigma, Vh



def multinomial(shape: torch.Tensor | int,
                k: torch.Tensor | int,
                dtype: torch.dtype = DTYPE,
                device: str = "cpu") -> torch.Tensor:
    """
    Define multinomial function for random matrix

    :param shape: int, the row size of random matrix
    :param k: int, the column size of random matrix
    :return:
    """
    sigma = torch.Tensor(1).uniform_(0, 1).to(dtype=dtype, device=device)
    mu = torch.Tensor(1).uniform_(0, 1).to(dtype=dtype, device=device)
    # sigma, mu = 1, 0
    x, y = torch.meshgrid(
        torch.linspace(-1, 1, int(shape), dtype=dtype, device=device),
        torch.linspace(-1, 1, int(k), dtype=dtype, device=device), indexing="ij")
    d = torch.sqrt(x ** 2 + y ** 2) + torch.Tensor(1).uniform_(0, 1).to(dtype=dtype, device=device) * x * y
    gaus = torch.exp(-((d - mu) ** 2 / (2.0 * sigma ** 2)))
    return gaus

########################################
#             decomposition            #
########################################


@torch.jit.script
def m_m_m(U_t: torch.Tensor, U_l: torch.Tensor, U_r: torch.Tensor) -> torch.Tensor:
    """
    Compute a matrix B inner product with the Kronecker product of U_l and U_r.

    :param U_t: torch.Tensor, transformation matrix
    :param U_l: torch.Tensor, left matrix
    :param U_r: torch.Tensor, right matrix
    :return: torch.Tensor, resulting tensor after transformation
    """
    dtype = U_t.dtype
    device = U_t.device  # Ensure computations stay on the same device
    U_t_x, U_t_y = U_t.shape
    U_l_x, U_l_y = U_l.shape
    U_r_x, U_r_y = U_r.shape

    B_t = torch.zeros((U_t_y, U_l_y, U_r_y), dtype=dtype, device=device)

    for i in range(U_l_y):
        for j in range(U_r_y):
            # Compute Kronecker product efficiently
            product = torch.kron(U_l[:, i].view(-1, 1), U_r[:, j].view(-1, 1))

            # Perform matrix multiplication
            B_t[:, i, j] = (U_t.T @ product).view(B_t[:, i, j].shape)

    return B_t


@torch.jit.script
def t_m_m(index: torch.Tensor,
          B: torch.Tensor,
          U_l: torch.Tensor,
          U_r: torch.Tensor,
          values: torch.Tensor,
          chunk_size: int = 8192) -> torch.Tensor:
    """
    Optimized tensor-matrix-matrix multiplication using einsum with reduced memory.

    :param index: Tensor of indices (1D tensor)
    :param B: Tensor B of shape (k0, k1, k2)
    :param U_l: Left transformation matrix of shape (n_l, k1)
    :param U_r: Right transformation matrix of shape (n_r, k2)
    :param values: 2D Tensor of shape (n_t, k0), where results will be accumulated
    :param chunk_size: Number of elements to process at a time (reduces memory usage)
    :return: Updated `values` tensor
    """

    U_l_x, U_r_x = U_l.shape[0], U_r.shape[0]
    num_indices = index.numel()

    # Process in chunks to reduce memory usage
    for start in range(0, num_indices, chunk_size):
        end = min(start + chunk_size, num_indices)
        idx_chunk = index[start:end]
        position = torch.arange(start, end, dtype=index.dtype, device=index.device)
        # Compute indices
        a = (idx_chunk % (U_l_x * U_r_x)) // U_r_x  # Extract 'a'
        b = (idx_chunk % (U_l_x * U_r_x)) % U_r_x   # Extract 'b'
        batch_indices = idx_chunk // (U_l_x * U_r_x)  # Extract batch indices
        # Efficiently gather only the necessary elements
        B_selected = B[batch_indices]  # Shape: (chunk_size, k1, k2)
        U_l_selected = U_l[a]          # Shape: (chunk_size, k1)
        U_r_selected = U_r[b]          # Shape: (chunk_size, k2)

        # Compute the contraction efficiently
        updates = torch.einsum('bij,bi,bj->b', B_selected, U_l_selected, U_r_selected)  # Shape: (chunk_size,)

        # Map updates into the correct `values` row and column
        row_indices = position % values.shape[0]  # Row indices in `values`
        col_indices = position // values.shape[0]  # Column indices in `values`

        # Use advanced indexing to accumulate values correctly
        values.index_put_((row_indices, col_indices), updates, accumulate=True)

    return values


########################################
#              polynomial              #
########################################

def hermite_polynomials(x: torch.Tensor, deg: int) -> torch.Tensor:
    """
    Compute Hermite polynomials up to degree `deg` for input `x` using recursion.

    :param x: torch.Tensor, input values
    :param deg: int, highest degree of Hermite polynomials
    :return: torch.Tensor of shape (len(x), deg+1), each column is H_n(x)
    """
    x = x.view(-1)  # Ensure x is a 1D tensor
    H = torch.zeros((x.shape[0], deg + 1), dtype=x.dtype, device=x.device)  # Storage for Hermite polynomials

    H[:, 0] = 1

    if deg > 0:
        H[:, 1] = 2 * x

    for n in range(2, deg + 1):
        H[:, n] = 2 * x * H[:, n - 1] - 2 * (n - 1) * H[:, n - 2]

    return H


def chebyshev_polynomials(x: torch.Tensor, deg: int) -> torch.Tensor:
    """
    Compute Chebyshev polynomials of the first kind up to degree `deg` for input `x` using recursion.

    :param x: torch.Tensor, input values
    :param deg: int, highest degree of Chebyshev polynomials
    :return: torch.Tensor of shape (len(x), deg+1), each column is T_n(x)
    """
    x = x.view(-1)  # Ensure x is a 1D tensor
    T = torch.zeros((x.shape[0], deg + 1), dtype=x.dtype, device=x.device)  # Storage for Chebyshev polynomials

    T[:, 0] = 1  # T_0(x) = 1
    if deg > 0:
        T[:, 1] = x  # T_1(x) = x

    for n in range(2, deg + 1):
        T[:, n] = 2 * x * T[:, n - 1] - T[:, n - 2]

    return T  # Shape: (num_samples, deg+1)


def laguerre_polynomials(x: torch.Tensor, deg: int) -> torch.Tensor:
    x = x.view(-1)
    L = torch.zeros((x.shape[0], deg + 1), dtype=x.dtype, device=x.device)

    L[:, 0] = 1
    if deg > 0:
        L[:, 1] = 1 - x

    for n in range(2, deg + 1):
        L[:, n] = ((2 * n - 1 - x) * L[:, n - 1] - (n - 1) * L[:, n - 2]) / n

    return L


class CubicHermiteSpline(nn.Module):
    def __init__(self, x, y, axis: int = 0, extrapolate: bool = True):
        super().__init__()
        y = torch.as_tensor(y).movedim(axis, 0)
        x = torch.as_tensor(x).reshape(-1).to(dtype=y.dtype, device=y.device)
        order = torch.argsort(x)
        x, y = x[order], y[order]
        assert bool((x[1:] > x[:-1]).all()), "`x` must be strictly increasing sequence."

        self.extrapolate = extrapolate
        self.value_shape = tuple(y.shape[1:])
        y = y.reshape(x.shape[0], -1)
        self.register_buffer("x", x)
        self.register_buffer("y", y)
        # fp16/bf16: fit in float32 (h**2 overflows fp16, linalg.solve has no half kernel), store in y.dtype
        cdt = self._compute_dtype(y.dtype)
        self.register_buffer("d", self._find_derivatives(x.to(cdt), y.to(cdt)).to(y.dtype))

    @staticmethod
    def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
        return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype

    @staticmethod
    def _find_derivatives(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x_new) -> torch.Tensor:
        x_new = torch.as_tensor(x_new).to(dtype=self.x.dtype, device=self.x.device).reshape(-1)

        # fp16/bf16: evaluate in float32 (c3 divides by h**2, which overflows fp16), return in y.dtype
        out_dtype = self.y.dtype
        cdt = self._compute_dtype(out_dtype)
        xs, ys, ds, x_new = self.x.to(cdt), self.y.to(cdt), self.d.to(cdt), x_new.to(cdt)

        i = torch.clamp(torch.searchsorted(xs, x_new, right=True) - 1, 0, xs.shape[0] - 2)
        h = (xs[i + 1] - xs[i]).unsqueeze(1)
        t = (x_new - xs[i]).unsqueeze(1)
        m = (ys[i + 1] - ys[i]) / h
        d0, d1 = ds[i], ds[i + 1]

        c2 = (3 * m - 2 * d0 - d1) / h
        c3 = (d0 + d1 - 2 * m) / h ** 2
        y_new = ys[i] + t * (d0 + t * (c2 + t * c3))

        if not self.extrapolate:
            outside = (x_new < xs[0]) | (x_new > xs[-1])
            y_new = y_new.masked_fill(outside.unsqueeze(1), float("nan"))

        return y_new.to(out_dtype).reshape((-1,) + self.value_shape)


class PchipInterpolator(CubicHermiteSpline):
    def __init__(self, x, y, axis: int = 0, extrapolate: bool = True):
        super().__init__(x, y, axis=axis, extrapolate=extrapolate)

    @staticmethod
    def _edge_case(h0, h1, m0, m1):
        d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)

        mask = torch.sign(d) != torch.sign(m0)
        mask2 = (torch.sign(m0) != torch.sign(m1)) & (torch.abs(d) > 3. * torch.abs(m0))
        mmm = (~mask) & mask2

        d = torch.where(mask, torch.zeros_like(d), d)
        d = torch.where(mmm, 3. * m0, d)
        return d

    @staticmethod
    def _find_derivatives(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        hk = (x[1:] - x[:-1]).unsqueeze(1)
        mk = (y[1:] - y[:-1]) / hk

        if y.shape[0] == 2:
            return torch.cat([mk, mk])

        smk = torch.sign(mk)
        condition = (smk[1:] != smk[:-1]) | (mk[1:] == 0) | (mk[:-1] == 0)

        w1 = 2 * hk[1:] + hk[:-1]
        w2 = hk[1:] + 2 * hk[:-1]
        whmean = (w1 / mk[:-1] + w2 / mk[1:]) / (w1 + w2)

        dk_inner = torch.where(condition, torch.zeros_like(whmean), 1.0 / whmean)
        dk_first = PchipInterpolator._edge_case(hk[0], hk[1], mk[0], mk[1])
        dk_last = PchipInterpolator._edge_case(hk[-1], hk[-2], mk[-1], mk[-2])
        return torch.cat([dk_first.unsqueeze(0), dk_inner, dk_last.unsqueeze(0)])


class Akima1DInterpolator(CubicHermiteSpline):
    def __init__(self, x, y, axis: int = 0, extrapolate: bool = False):
        super().__init__(x, y, axis=axis, extrapolate=extrapolate)

    @staticmethod
    def _find_derivatives(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dx = (x[1:] - x[:-1]).unsqueeze(1)
        if y.shape[0] == 2:
            mk = (y[1:] - y[:-1]) / dx
            return torch.cat([mk, mk])

        m_inner = (y[1:] - y[:-1]) / dx
        m1 = 2. * m_inner[0] - m_inner[1]
        m0 = 2. * m1 - m_inner[0]
        m_2 = 2. * m_inner[-1] - m_inner[-2]
        m_1 = 2. * m_2 - m_inner[-1]
        m = torch.cat([m0.unsqueeze(0), m1.unsqueeze(0), m_inner, m_2.unsqueeze(0), m_1.unsqueeze(0)])

        t = .5 * (m[3:] + m[:-3])
        dm = torch.abs(m[1:] - m[:-1])
        f1 = dm[2:]
        f2 = dm[:-2]
        f12 = f1 + f2
        ind = f12 > 1e-9 * torch.max(f12)
        t_def = (f1 * m[1:-2] + f2 * m[2:-1]) / torch.where(ind, f12, torch.ones_like(f12))
        return torch.where(ind, t_def, t)


class CubicSpline(CubicHermiteSpline):
    def __init__(self, x, y, axis: int = 0, extrapolate: bool = True):
        super().__init__(x, y, axis=axis, extrapolate=extrapolate)

    @staticmethod
    def _find_derivatives(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        dx = x[1:] - x[:-1]
        slope = (y[1:] - y[:-1]) / dx.unsqueeze(1)

        if n == 2:
            return torch.cat([slope, slope])

        A = torch.zeros((n, n), dtype=y.dtype, device=y.device)
        b = torch.zeros((n, y.shape[1]), dtype=y.dtype, device=y.device)

        if n == 3:
            A[0, 0], A[0, 1] = 1, 1
            A[1, 0], A[1, 1], A[1, 2] = dx[1], 2 * (dx[0] + dx[1]), dx[0]
            A[2, 1], A[2, 2] = 1, 1
            b[0] = 2 * slope[0]
            b[1] = 3 * (dx[0] * slope[1] + dx[1] * slope[0])
            b[2] = 2 * slope[1]
            return torch.linalg.solve(A, b)

        i = torch.arange(1, n - 1, device=y.device)
        A[i, i - 1] = dx[1:]
        A[i, i] = 2 * (dx[:-1] + dx[1:])
        A[i, i + 1] = dx[:-1]
        b[1:-1] = 3 * (dx[1:].unsqueeze(1) * slope[:-1] + dx[:-1].unsqueeze(1) * slope[1:])

        d = x[2] - x[0]
        A[0, 0], A[0, 1] = dx[1], d
        b[0] = ((dx[0] + 2 * d) * dx[1] * slope[0] + dx[0] ** 2 * slope[1]) / d

        d = x[-1] - x[-3]
        A[-1, -1], A[-1, -2] = dx[-2], d
        b[-1] = (dx[-1] ** 2 * slope[-2] + (2 * d + dx[-1]) * dx[-2] * slope[-1]) / d

        return torch.linalg.solve(A, b)


# polynomial fit function dictionary
POLYFIT = {"cheb": chebyshev_polynomials,
           "herm": hermite_polynomials,
           "lagu": laguerre_polynomials,
           "none": None}

POLYFIT_COMBINED = {"pchip": PchipInterpolator,
                    "cusp": CubicSpline,
                    "akima": Akima1DInterpolator}


POLYVAL = {"cheb": chebyshev_polynomials,
           "herm": hermite_polynomials,
           "lagu": laguerre_polynomials}

POLYVAL_COMBINED = {"pchip": None,
                    "cusp": None,
                    "akima": None}


def avail_poly() -> dict[str, Callable[..., Any] | None]:
    return POLYFIT | POLYFIT_COMBINED


def construction_polynomial(U_t: torch.Tensor,
                            poly: str,
                            deg: int,
                            quad: Union[torch.Tensor, list],
                            dtype: torch.dtype = DTYPE) -> torch.Tensor:
    """
    Each column in the U_t will be interpolated by polynomial indicated
    by poly with its degree deg.

    :param U_t: torch.Tensor,
    :param poly: str, polynomial name
    :param deg: int, degree of polynomial
    :param quad: torch.Tensor
    :return: U_c: torch.Tensor,
    """

    if poly in POLYVAL:
        H = POLYFIT[poly](torch.as_tensor(quad), int(deg)).to(dtype=U_t.dtype, device=U_t.device)
        Q, R = torch.linalg.qr(H, mode='reduced')  # Q: (N, deg+1), R: (deg+1, deg+1)
        U_c = torch.linalg.solve(R, Q.T @ U_t)
        U_c = U_c.to(dtype=dtype, device=U_t.device)
    elif poly in POLYFIT_COMBINED:
        U_c = POLYFIT_COMBINED[poly](quad, U_t.to(dtype), axis=0)
    else:
        raise KeyError("Unknown polynomial fit")
    return U_c


def reconstruction_polynomial(U_c: torch.Tensor | CubicHermiteSpline,
                              poly: str,
                              quad: Union[torch.Tensor, list],
                              dtype: torch.dtype = DTYPE) -> torch.Tensor:
    """
    U_t will be reconstructed from polynomial basis U_c.

    :param U_c: torch.Tensor
    :param poly: str, polynomial name
    :param quad: torch.Tensor
    :return: U_t: torch.Tensor, full basis reconstructed by polynomial
    """

    if poly in POLYVAL:
        deg = U_c.shape[0] - 1
        H = POLYVAL[poly](torch.as_tensor(quad), deg).to(dtype=U_c.dtype, device=U_c.device)
        U_t = (H @ U_c).to(dtype=dtype, device=U_c.device)
    elif poly in POLYFIT_COMBINED:
        U_t = U_c(quad).to(dtype=dtype)
    else:
        raise KeyError("Unknown polynomial fit")
    return U_t


def print_logo():
    logo = r"""
╔═══════════════════════════════════════════╗
║   ████████╗███████╗███╗   ██╗ ██████╗     ║
║   ╚══██╔══╝██╔════╝████╗  ██║██╔═══██╗    ║
║      ██║   █████╗  ██╔██╗ ██║██║   ██║    ║
║      ██║   ██╔══╝  ██║╚██╗██║██║  ███║    ║
║      ██║   ███████╗██║ ╚████║╚██████╔██╗  ║
║      ╚═╝   ╚══════╝╚═╝  ╚═══╝ ╚═════╝╚═╝  ║
║           Powered by Zixing QIU           ║
║         zixing.qiu.sci@gmail.com          ║
║            All rights preserved           ║
╚═══════════════════════════════════════════╝
"""
    print(logo)
