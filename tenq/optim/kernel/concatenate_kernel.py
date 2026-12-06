import torch

from ...nuwa import reconstruction_polynomial, DTYPE
from ...nuwa import Node
from .kernel import Kernel
from ..util import kron_concatenate
from ..util_cuda import kron_concatenate_cuda
from ...nuwa.util_cuda import reconstruction_polynomial_cuda

"""
Concatenate kernel

The indices are propagated by the dimension.
"""


class Concatenate_Kernel(Kernel):
    """
    IN PROGRAMING

    """

    def __init__(self):
        super().__init__(name="Concatenate_Kernel")


    @staticmethod
    def node_forward(self: Node,
                     coor,
                     U_l,
                     U_r,
                     activation,
                     LN,
                     DO_rate,
                     poly,
                     dtype=DTYPE,
                     cuda_kernel: bool = False,
                     *args,
                     **kwargs):
        """
        Forward propagation

        :param dtype:
        :param DO_rate:
        :param BN:
        :param node:
        :return:
        """
        kron = kron_concatenate_cuda if cuda_kernel else kron_concatenate

        if self.is_root():
            B_t = self.get_param("B_t")
            kron_prod = kron(U_l, U_r)
            A_predict = kron_prod @ B_t

            return A_predict

        if self.is_inner():
            """
            index flow in preparation
            """
            B_t = self.get_param("B_t")

            kron_prod = kron(U_l=U_l,
                             U_r=U_r)

            U_t = kron_prod @ B_t

            # activation function
            if activation is not None:
                U_t = activation(U_t)

            # layer normalisation
            if LN:
                layer_norm = self.get_param("LN")
                U_t = layer_norm(U_t)

            # Dropout layer
            thres = torch.rand(U_t.shape, dtype=U_t.dtype, device=U_t.device)
            U_t = U_t.masked_fill(thres <= DO_rate, 0)

            return U_t.to(dtype)

        if self.is_leaf():
            mode = self.get_buffer("mode")
            coor_node = coor[:, mode]

            U_c = self.get_buffer("U_c")
            U_t = (reconstruction_polynomial_cuda if cuda_kernel
                   else reconstruction_polynomial)(U_c, poly, coor_node, dtype)

            return U_t.to(dtype)



