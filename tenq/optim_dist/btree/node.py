from typing import Any, Union, Self

import torch

from tenq.nuwa import BNode, DTYPE, reconstruction_polynomial
from ...optim.util import kron_concatenate
from ...optim.util_cuda import kron_concatenate_cuda
from ...nuwa.util_cuda import reconstruction_polynomial_cuda


class RemoteNode(BNode):

    def __init__(self,
                 id: int = -1,
                 parent: int = -1,
                 left: int = -1,
                 right: int = -1,
                 buffer: Any = None,
                 param: Any = None,
                 *args,
                 **kwargs):
        super().__init__(id=id, parent=parent, left=left, right=right)
        if buffer is not None:
            self.update_buffer(buffer)
        if param is not None:
            self.update_param(param)

    def forward(
            self,
            feature,
            U_l,
            U_r,
            activation=None,
            BN: bool = False,
            LN: bool = False,
            DO_rate=0,
            poly: str = "none",
            dtype: torch.dtype = DTYPE,
            cuda_kernel: bool = False):

        kron = kron_concatenate_cuda if cuda_kernel else kron_concatenate

        if self.is_leaf():
            feature = feature

            mode = self.get_buffer("mode")
            self.update_buffer({"index": feature[:, mode]})

            """ reconstruct base in each step """
            coor = self.get_buffer("index")
            U_c = self.get_buffer("U_c")
            U_t = (reconstruction_polynomial_cuda if cuda_kernel
                   else reconstruction_polynomial)(U_c, poly, coor, dtype)

        elif self.is_inner():
            kron_prod = kron(U_l=U_l,
                             U_r=U_r)
            U_t = kron_prod @ self.B_t

        elif self.is_root():
            kron_prod = kron(U_l, U_r)
            U_t = kron_prod @ self.B_t

        else:
            raise Exception

        return U_t

def node_func(func):
    """

    """
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)  # Call the original function
        return result
    return wrapper

def remote_update_forward(node_rref, func):
    return node_rref.local_update_forward(func)

def remote_is_root(node_rref):
    return node_rref.local_value().is_root()

def remote_is_inner(node_rref):
    return node_rref.local_value().is_inner()

def remote_is_leaf(node_rref):
    return node_rref.local_value().is_leaf()


def remote_update_buffer(node_rref, buffer: Union[dict, list]):
    return node_rref.local_value().update_buffer(buffer)

def remote_get_buffer(node_rref, buffer: Union[dict, list]):
    return node_rref.local_value().get_buffer(buffer)

def remote_clean_buffer(node_rref, buffer: Union[dict, list]):
    return node_rref.local_value().clean_buffer(buffer)

def remote_update_parameter(node_rref, params: Union[dict, list], requires_grad=True):
    return node_rref.local_value().update_param(params, requires_grad)

def remote_get_parameter(node_rref, params: Union[dict, list]):
    return node_rref.local_value().get_param(params)


