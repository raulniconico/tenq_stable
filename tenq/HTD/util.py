from typing import Union

import torch
from ..nuwa import BNode, construction_polynomial, reconstruction_polynomial, NodeTask, DTYPE
from ..nuwa.util_cuda import construction_polynomial_cuda, reconstruction_polynomial_cuda


def node_construction_FBR(node: BNode,
               poly,
               deg: int = 3,
               quad: Union[torch.Tensor, list] = None,
               dtype: torch.dtype = DTYPE,
               cuda_kernel: bool = False):
    """
    Calculate polynomials of U_t in the target node with given coordinates or no coordinate by using polynomial fit.

    :param node: Node
    :param poly: str, polynomial name
    :param deg: int, degree of the polynomial
    :param quad: coordinates for an interpolation.
    :param dtype: type, dtype of data
    :param cuda_kernel: bool, use the CUDA kernels in nuwa.util_cuda

    :return: None
    """

    ############### leaves and inner
    if node.is_leaf():
        U_t = node.get_buffer('U_t')
        # update d: dimension 1 of U_t for polynomial reconstruction

        # polynomial interpolation of U_t
        if quad is not None:
            mode = node.get_buffer("mode")
            quad_node = torch.as_tensor(quad[mode[0]]).to(dtype=dtype, device=U_t.device)
        else:
            quad_node = torch.linspace(0, U_t.shape[0] - 1, U_t.shape[0], dtype=dtype, device=U_t.device)
        node.update_buffer({"quad": quad_node})


        U_c = (construction_polynomial_cuda if cuda_kernel else construction_polynomial)(U_t=U_t, poly=poly, deg=deg, quad=quad_node, dtype=dtype)

        node.update_buffer({"U_c": U_c})
        node.clean_buffer("U_t")

def node_reconstruction_FBR(btree,
                            poly: str = None,
                            quad: torch.Tensor = None) -> None:
    """
    Reconstruction

    :param btree: Btree, binary tree
    :param poly: str, polynomials to be used, None by default
    :param quad: torch.Tensor, quadrature for the polynomials, None by default
    :return: None
    """

    def node_reconstruction_polynomial_on_leaf(node: BNode,
                                               poly_base,
                                               quad: Union[torch.Tensor, list] = None,
                                               dtype=DTYPE) -> None:
        """


        Node method, reconstruction U_t from U_c
        :param node: Node
        :param poly_base: list of int, polynomial base
        :param quad: torch.Tensor,
        :param dtype: torch.dtype
        :return: None
        """
        if node.is_leaf():
            # customized coordinates
            if quad is not None:
                mode = node.get_buffer("mode")
                quad_node = quad[mode[0]]
            else:
                quad_node = node.get_buffer("quad")

            # reconstruction
            U_c = node.get_buffer("U_c")
            U_t = (reconstruction_polynomial_cuda if getattr(btree, "cuda_kernel", False)
                   else reconstruction_polynomial)(U_c, poly_base, quad_node, dtype)
            node.update_buffer({"U_t": U_t})

    btree.distribute_task(
        NodeTask(node_reconstruction_polynomial_on_leaf,
                 poly,
                 quad,
                 btree.dtype),
        sequence="leaves_to_root", start_node_task=True)
