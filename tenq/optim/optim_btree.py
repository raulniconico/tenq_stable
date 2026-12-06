from functools import partial
from math import prod
from typing import Union
import torch

from ..HTD import HT_Btree, NodeTask, node_construction_FBR
from ..nuwa import DTYPE, BNode, Node
from ..nuwa.util import svd_random, nmode_matricize, multinomial
from ..nuwa.F.NN import ACTIVATIONS, BatchNorm, LayerNorm
from ..nuwa import construction_polynomial, reconstruction_polynomial
from ..nuwa.util_cuda import construction_polynomial_cuda, reconstruction_polynomial_cuda

from .kernel import *
from .util import kron_concatenate
from .util_cuda import kron_concatenate_cuda


class Optim_Btree(HT_Btree):
    """
    Optim Btree is the heritages HT_Btree, it provides optimization learning methods for learning the transfer tensors
    and factors.
    The Kernel of Optim Btree defines how the values go through the Btree. They are independently of the FBR property of
    the Btree.
    """

    # Available kernels for Btree
    KERNEL = {"HTD": HTD_kernel,
              "concatenate": Concatenate_Kernel}
    INITIALISATION = ["none", "xavier_normal", "xavier_uniform", "rankwise"]

    def __init__(self,
                 k: Union[dict, int],
                 shape: tuple,
                 kernel: str,
                 mode: dict | None = None,
                 initialisation: str = "none",
                 init_rate: float = 1.0,
                 activation: str = None,
                 BN: bool = False,
                 LN: bool = False,
                 name: str = "Optim_Btree",
                 device="cpu",
                 dtype=DTYPE,
                 cuda_kernel: bool = False):

        # with a combined mode, the number of leaves is (number of nodes + 1) / 2 instead of len(shape)
        super().__init__(k=k, dim=len(shape) if mode is None else (len(mode) + 1) // 2, mode=mode, device=device, dtype=dtype, cuda_kernel=cuda_kernel)
        self.name = name
        self.shape = shape
        self.k = k
        self.BN = BN
        self.LN = LN
        self.activation = activation
        self.initialisation = initialisation
        self.init_rate = init_rate

        self.kernel = kernel

        Optim_Btree.init(self)


    def print(self):
        print(
            f"""
        {self.name}:\n
        shape: {self.shape} \n
        device: {self.device} \n
        model: {self.get_buffer("model")} \n
        dtype: {self.dtype} \n
        """)

    @property
    def kernel(self):
        return self._kernel

    @kernel.setter
    def kernel(self, kernel: str):
        assert kernel in self.KERNEL, "kernel must be one of: " + ", ".join(self.KERNEL)
        self._kernel = self.KERNEL[kernel]

    @property
    def shape(self):
        return self._shape

    @shape.setter
    def shape(self, shape: tuple | None):

        self._shape = torch.zeros((len(self.get_ids()), 1), dtype=torch.int64)

        for i, id in enumerate(self.get_leaves().tolist()):
            # combined (coupled) leaves hold the product of their modes' sizes
            self._shape[id] = prod(shape[int(m)] for m in self.mode[id])

        for id in self.traverse("leaves-to-root"):
            node_left = self.get_left(id)
            node_right = self.get_right(id)
            shape_left = self._shape[node_left] if node_left != -1 else 1
            shape_right = self._shape[node_right] if node_left != -1 else 1

            if not self.is_leaf(id):
                self._shape[id] = shape_left * shape_right

    @property
    def initialisation(self):
        return self._initialisation

    @initialisation.setter
    def initialisation(self, initialisation: str):
        assert initialisation in self.INITIALISATION, "initialisation must be one of: " + ", ".join(self.INITIALISATION)
        self._initialisation = initialisation

    @property
    def BN(self) -> bool:
        """
        Batch normalisation
        :return:
        """
        return self._BN

    @BN.setter
    def BN(self, BN: bool = True):
        """

        :param BN: bool, default True, to set using batch normalization
        :return:
        """
        self._BN = BN

    @property
    def LN(self) -> bool:
        """
        Layer normalisation

        :return:
        """
        return self._LN

    @LN.setter
    def LN(self, LN: bool = True):
        """
        Layer normalization

        :param LN: bool, default True, to set using batch normalization
        :return:
        """
        self._LN = LN

    @property
    def activation(self):
        """
        activation function

        :return:
        """
        return self._activation

    @activation.setter
    def activation(self, activation: str = None):
        """
        activation function to be used in training
        (Currently only supported in "HTD kernel")

        :param activation: str, name of activation function
        :return: None
        """
        if activation is not None:
            assert activation in ACTIVATIONS.keys(), f"Activation {activation} is not in {ACTIVATIONS.keys()}"
            self._activation = ACTIVATIONS[activation]() if ACTIVATIONS[activation] is not None else None
        else:
            self._activation = None

    def params(self):
        params = {}
        for id in self.get_ids().tolist():
            if self.is_root(id) or self.is_inner(id):
                node = self.get_nodes(id)
                node_param = {}
                B_t = node.get_param("B_t")
                node_param["B_t"] = B_t
                if self.BN:
                    node_param["BN_gamma"] = node.get_param("BN").gamma
                    node_param["BN_beta"] = node.get_param("BN").beta
                if self.LN:
                    node_param["LN_gamma"] = node.get_param("LN").gamma
                    node_param["LN_beta"] = node.get_param("LN").beta
                params.update({id: node_param})
        return params


    def init_factors(self, A: torch.Tensor = None):

        def _init_factors(node: BNode,
                          k: int,
                          shape: int,
                          A: torch.Tensor = None,
                          random_p: int = 10,
                          dtype=DTYPE) -> None:
            """
            Initialise the factors of the tree.

            The factors are initialized randomly as matrices.

            First, generate a multinomial random matrix; its mean and std are randomly initialized. Then, this matrix is
             SVD and finally only the left factor of SVD is stocked.

            :param A: torch.Tensor, None by default. Target tensor to be optimised.
            :param random_p: int, 10 by default. Random factor of randomised SVD
            :param random_c:
            :return: None
            """

            if node.is_leaf():
                if A is not None:
                    I_t = node.get_buffer("mode")
                    A_t = nmode_matricize(A, I_t)
                    U_t, S, VH = svd_random(A_t, k, random_p, full_matrices=False)
                    node.update_buffer({"U_t": U_t.to(dtype=dtype)})
                    node.update_buffer({"rank": U_t.shape[1]})

                else:
                    if shape >= k:
                        random_matrix = multinomial(shape, k, dtype=dtype)
                        U_t, S, VH = svd_random(random_matrix, k, random_p, full_matrices=True)
                        node.update_buffer({"U_t": U_t.to(dtype)})
                        node.update_buffer({"rank": U_t.shape[1]})
                    else:
                        random_matrix = multinomial(k, shape, dtype=dtype)
                        U_t, S, VH = svd_random(random_matrix, k, random_p, full_matrices=True)
                        node.update_buffer({"U_t": U_t[:shape, :].to(dtype)})
                        node.update_buffer({"rank": U_t.shape[1]})

        for node_id in self.get_leaves().tolist():
            node = self.get_nodes(node_id)
            _init_factors(node=node,
                               k=self.k[node_id],
                               shape=int(self.shape[node_id][0]),
                               A=A,
                               dtype=self.dtype)

    def init_weights(self):
        def _init_weights(node: Node,
                          k: int,
                          k_l: int,
                          k_r: int,
                          shape_l: int,
                          shape_r: int,
                          initialisation: str,
                          init_rate: float,
                          BN: bool = False,
                          LN: bool = False,
                          dtype: torch.dtype = DTYPE,
                          device: str = "cpu",
                          *args, **kwargs):
            """
            Initial B_t in Btree.

            :return: None
            """

            # Root node
            if node.is_root():

                if initialisation == "xavier_normal":
                    sigma = (2 / (k_l * k_r * 1)) ** 0.5
                    B_t = torch.normal(0, sigma, size=(k_l * k_r, 1)) * init_rate
                elif initialisation == "xavier_uniform":
                    sigma = (6 / (k_l * k_r * 1)) ** 0.5
                    B_t = torch.empty((k_l * k_r, 1)).uniform_(-sigma, sigma) * init_rate
                elif initialisation == "rankwise":
                    B_t = torch.randn(k_l * k_r, 1) * (1 / (k_l * k_r)) ** 0.5 * init_rate
                elif initialisation == "none":
                    B_t = torch.ones((k_l * k_r, 1)) / (k_l * k_r) * init_rate
                else:
                    raise Exception("Initialisation method is not supported!")

                node.update_param({"B_t": B_t.to(dtype)})

            # Inner node
            elif node.is_inner():
                if initialisation == "xavier_normal":
                    sigma = (2 / (k_l * k_r * k)) ** 0.5
                    B_t = torch.normal(0, sigma, size=(k_l * k_r, k)) * init_rate
                elif initialisation == "xavier_uniform":
                    sigma = (6 / (k_l * k_r * k)) ** 0.5
                    B_t = torch.empty((k_l * k_r, k)).uniform_(-sigma, sigma) * init_rate
                elif initialisation == "rankwise":
                    B_t = torch.randn(k_l * k_r, k) * (1 / (k_l * k_r)) ** 0.5 * init_rate
                elif initialisation == "none":
                    B_t = torch.ones((k_l * k_r, k)) / (k_l * k_r * k) * init_rate
                else:
                    raise Exception("Initialisation method is not supported!")

                node.update_param({"B_t": B_t.to(dtype)})

            if node.is_root() or node.is_inner():
                if BN:
                    batch_norm = BatchNorm(d=k, dtype=self.dtype)
                    node.update_param({"BN": batch_norm})
                if LN:
                    layer_norm = LayerNorm(d=k, dtype=self.dtype)
                    node.update_param({"LN": layer_norm})


        for node_id in self.get_non_leaf().tolist():
            _init_weights(node=self.get_nodes(node_id),
                               k=self.k[node_id],
                               k_l=self.k[self.get_left(node_id)],
                               k_r=self.k[self.get_right(node_id)],
                               shape_l=int(self.shape[self.get_left(node_id)][0]),
                               shape_r=int(self.shape[self.get_right(node_id)][0]),
                               initialisation=self.initialisation,
                               init_rate=self.init_rate,
                               BN=self.BN,
                               LN=self.LN,
                               dtype=self.dtype)

    def init_kernel(self):

        def _init_kernel(node, kernel):
            """
            Set the forward and backward propagation from kernel

            :return:
            """
            node.node_forward = partial(kernel.node_forward, node)
            node.node_backward = partial(kernel.node_backward, node)
            node.node_init_index = partial(kernel.node_init_index, node)

        for node in self.get_nodes():
            _init_kernel(node, self.kernel)


    def init_shape(self):

        def node_init_shape(node, shape):
            node_shape = shape[node.get_id()]
            node.update_buffer({"shape": node_shape})

        self.distribute_task(NodeTask(node_init_shape, self.shape), start_node_task=True)


    def init(self, A: torch.Tensor = None):
        assert self.shape is not None, f"The shape must be defined!"
        assert self.k is not None, f"The k must be defined!"

        # kernel provides node forward, back functions
        self.init_kernel()
        self.init_shape()

        # init B_t, U_t
        self.init_factors(A)
        self.init_weights()

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def backward(self, *args, **kwargs):
        raise NotImplementedError

    def clear(self):
        raise NotImplementedError

    def predict(self, *args, **kwargs):
        raise NotImplementedError


class HTD_Optim_Btree(Optim_Btree):

    def __init__(self,
                 k: Union[dict, int],
                 shape: tuple,
                 mode: dict | None = None,
                 initialisation: str = "xavier_normal",
                 init_rate: float = 1.0,
                 kernel: str = "HTD",
                 activation: str = None,
                 BN: bool = False,
                 LN: bool = False,
                 DO_rate: float = 0.,
                 device: str = "cpu",
                 dtype=DTYPE,
                 cuda_kernel: bool = False):

        super(HTD_Optim_Btree, self).__init__(name="HTD_Optim_Btree",
                                              k=k,
                                              shape=shape,
                                              mode=mode,
                                              kernel=kernel,
                                              initialisation=initialisation,
                                              init_rate=init_rate,
                                              activation=activation,
                                              BN=BN,
                                              LN=LN,
                                              device=device,
                                              dtype=dtype,
                                              cuda_kernel=cuda_kernel,
                                              )

        self.DO_rate = DO_rate

    def forward(self, index):

        U_t_list = [None for _ in range(len(self.get_nodes()))]

        for node_id in self.get_ids().flip(0).tolist():
            node = self.get_nodes(node_id)
            left_id = self.get_left(node_id)
            right_id = self.get_right(node_id)


            U_t_list[node_id] = node.node_forward(index=index,
                                                  U_l = U_t_list[left_id],
                                                  U_r = U_t_list[right_id],
                                                  activation=self.activation,
                                                  BN=self.BN,
                                                  LN=self.LN,
                                                  DO_rate=self.DO_rate,
                                                  dtype=self.dtype,
                                                  cuda_kernel=self.cuda_kernel)
        self._output = U_t_list[self.get_root()]
        return self._output

    def backward(self, grad_0) -> None:
        self._output.backward(grad_0)


    def predict(self, feature):
        raise NotImplementedError




class HT_FBR_Optim_Btree(Optim_Btree):

    def __init__(self,
                 k: Union[dict, int],
                 shape: Union[tuple],
                 kernel: str = "concatenate",
                 mode: dict | None = None,
                 initialisation: str = "none",
                 init_rate: float = 1.0,
                 activation: str = None,
                 BN: bool = False,
                 LN: bool = False,
                 DO_rate: float = 0.,
                 poly: str = "none",
                 deg: Union[int, dict] = None,
                 quad: Union[torch.Tensor, list, tuple] = None,
                 device: str = "cpu",
                 dtype=DTYPE,
                 cuda_kernel: bool = False,
                 *args,
                 **kwargs):

        super(HT_FBR_Optim_Btree, self).__init__(k=k,
                                                 shape=shape,
                                                 kernel = kernel,
                                                 mode=mode,
                                                 initialisation=initialisation,
                                                 init_rate=init_rate,
                                                 activation=activation,
                                                 BN=BN,
                                                 LN=LN,
                                                 name="HT-FBR_Optim_Btree",
                                                 device=device,
                                                 dtype=dtype,
                                                 cuda_kernel=cuda_kernel)
        if quad is not None:
            assert len(quad) == len(
                shape), "'quad' should be a list whose length is equal to the dimension of 'shape'"

        self.DO_rate = DO_rate
        self.poly = poly
        self.deg = deg
        self.quad = quad

        self.init()

    @property
    def interval(self) -> list:
        assert self.quad is not None
        inter = []
        for i in range(self.dim):
            inter.append((torch.min(torch.as_tensor(self.quad[i])), torch.max(torch.as_tensor(self.quad[i]))))
        return inter

    @interval.setter
    def interval(self, interval):
        return

    def construct_poly(self):
        assert self.poly is not None, f"The poly must be defined!"
        assert self.quad is not None, f"The quad must be defined!"
        assert self.deg is not None, f"The deg must be defined!"

        if self.poly != "none":
            for id in self.get_leaves().tolist():
                node = self.get_nodes(id)
                # combined leaves keep their grid U_t, interpolated by tensor product in forward
                if len(self.mode[id]) > 1:
                    continue
                node_construction_FBR(node=node, poly=self.poly, deg=self.deg[id], quad=self.quad, dtype=self.dtype,
                                      cuda_kernel=self.cuda_kernel)


    def init(self, A: torch.Tensor = None):
        assert self.shape is not None, f"The shape must be defined!"
        assert self.k is not None, f"The k must be defined!"

        super(HT_FBR_Optim_Btree, self).init()
        self.construct_poly()

    def forward(self, coor):

        U_t_list = [None for _ in range(len(self.get_nodes()))]

        for node_id in self.get_ids().flip(0).tolist():
            node = self.get_nodes(node_id)
            left_id = self.get_left(node_id)
            right_id = self.get_right(node_id)

            if node.is_leaf() and len(self.mode[node_id]) > 1 and self.poly != "none":
                U_t_list[node_id] = self._combined_leaf_forward(node_id, coor)
                continue

            U_t_list[node_id] = node.node_forward(coor=coor,
                                                  U_l=U_t_list[left_id],
                                                  U_r=U_t_list[right_id],
                                                  poly=self.poly,
                                                  activation=self.activation,
                                                  LN=self.LN,
                                                  DO_rate=self.DO_rate,
                                                  dtype=self.dtype,
                                                  cuda_kernel=self.cuda_kernel)
        self._output = U_t_list[self.get_root()]
        return self._output

    def _combined_leaf_forward(self, node_id: int, coor: torch.Tensor) -> torch.Tensor:
        """
        Combined (coupled) leaf: U(x_m1, x_m2, ...) = (W_m1 (x) W_m2 (x) ...) @ U_t, where W_m are the 1D cardinal
        weights of 'poly' on quad[m] (polynomial fit of the identity) and (x) is the row-wise Kronecker product.
        """
        assert self.quad is not None, "combined leaves need 'quad' to interpolate"
        node = self.get_nodes(node_id)
        U_t = node.get_buffer("U_t")
        construct = construction_polynomial_cuda if self.cuda_kernel else construction_polynomial
        reconstruct = reconstruction_polynomial_cuda if self.cuda_kernel else reconstruction_polynomial
        kron = kron_concatenate_cuda if self.cuda_kernel else kron_concatenate

        W = None
        for m in self.mode[node_id]:
            m = int(m)
            quad_m = torch.as_tensor(self.quad[m]).to(dtype=self.dtype, device=U_t.device)
            eye = torch.eye(quad_m.numel(), dtype=self.dtype, device=U_t.device)
            U_c_m = construct(U_t=eye, poly=self.poly, deg=self.deg[node_id], quad=quad_m, dtype=self.dtype)
            W_m = reconstruct(U_c_m, self.poly, coor[:, [m]], self.dtype).reshape(coor.shape[0], -1)
            W = W_m if W is None else kron(W, W_m)
        return (W @ U_t).to(self.dtype)


    def backward(self, grad_0) -> None:
        self._output.backward(grad_0)


    def grad(self, feature: torch.Tensor, h: float = 1e-6) -> torch.Tensor:
        assert self.quad is not None, f"the interpolation of coordinates should not be None. To set, use tree.quad = "
        for i in range(self.dim):
            assert self.interval[i][0] < feature[0, i] < self.interval[i][1], \
                "the feature index should be in the interval of 'tree.quad'"

        gradient = torch.zeros((self.dim, 1), dtype=self.dtype)
        for i in range(self.dim):
            feature_left = feature.clone()
            feature_left[0, i] = feature_left[0, i] - h
            feature_right = feature.clone()
            feature_right[0, i] = feature_right[0, i] + h
            gradient[i, 0] = ((self.predict(feature_right) - self.predict(feature_left)) / (2 * h)).item()
        return gradient

    def predict(self, feature):
        DO_rate, self.DO_rate = self.DO_rate, 0.
        with torch.no_grad():
            A_predict = self.forward(feature)
        self.DO_rate = DO_rate
        return A_predict
