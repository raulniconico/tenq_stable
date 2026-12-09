import torch

from .kernel import Kernel

from ...nuwa import Node
from ...nuwa import DTYPE
from ..util import t_m_m_with_kron_prod_HTD
from ..util_cuda import t_m_m_with_kron_prod_HTD_cuda

class HTD_kernel(Kernel):
    def __init__(self):
        super().__init__(name="HTD_Kernel")

    @staticmethod
    def node_forward(self: Node,
                     index,
                     U_l,
                     U_r,
                     activation,
                     BN: bool,
                     LN:bool,
                     DO_rate: float,
                     dtype=DTYPE,
                     cuda_kernel: bool = False,
                     *args,
                     **kwargs):
        """
        Forward propagation

        :param node:
        :param feature:
        :param activation:
        :param BN:

        The factors (rows) of truncation of U_t by tmm and mmm are concat in row major

        :param dtype:

        :return:
        """
        if self.is_leaf():
            return self.get_buffer("U_t")

        if self.is_inner() or self.is_root():
            tmm = t_m_m_with_kron_prod_HTD_cuda if cuda_kernel else t_m_m_with_kron_prod_HTD
            B_t = self.get_param("B_t")
            device = B_t.device

            """ root """
            if self.is_root():
                A_predict = torch.zeros((index.numel(), 1), dtype=dtype, device=device)
                # the kron rows are not used here: a 0-row kron_prod means none are materialised
                kron_prod = torch.zeros((0, B_t.shape[0]), dtype=dtype, device=device)

                A_predict, kron_prod = tmm(
                    index.reshape((-1,)).to(dtype=torch.int64, device=device), B_t, U_l, U_r, A_predict, kron_prod)

                return A_predict.to(dtype)

            """ inner """
            if self.is_inner():

                if cuda_kernel:
                    # every entry is needed, so (U_l (x) U_r) @ B_t is two GEMMs:
                    # Y[a, j, t] = sum_i U_l[a, i] B_t[i*k_r + j, t];  U_t[a*n_r + x, t] = sum_j U_r[x, j] Y[a, j, t]
                    k_l, k_r, k_0 = U_l.shape[1], U_r.shape[1], B_t.shape[1]
                    Y = (U_l @ B_t.reshape(k_l, k_r * k_0)).reshape(U_l.shape[0], k_r, k_0)
                    U_t = torch.einsum("xj,ajt->axt", U_r, Y).reshape(-1, k_0)
                else:
                    U_t = torch.zeros((U_l.shape[0] * U_r.shape[0], B_t.shape[1]), dtype=dtype, device=device)
                    index_inner = torch.arange(U_l.shape[0] * U_r.shape[0] * B_t.shape[1], device=device)
                    kron_prod = torch.zeros((U_l.shape[0] * U_r.shape[0], B_t.shape[0]), dtype=dtype, device=device)
                    U_t, kron_prod = tmm(index_inner, B_t, U_l, U_r, U_t, kron_prod)

                """ batch normalisation """
                if BN:
                    batch_norm = self.get_param("BN")
                    U_t = batch_norm(U_t)

                # activation function
                if activation is not None:
                    U_t = activation(U_t.to(dtype))

                # Dropout layer
                thres = torch.rand(U_t.shape, dtype=dtype, device=device)
                U_t = U_t.masked_fill(thres <= DO_rate, 0)

                return U_t



