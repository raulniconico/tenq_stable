import os
import time
from typing import Union, List
import torch
from torch.distributed import rpc
from torch.distributed.nn import RemoteModule
from torch.futures import wait_all

from tenq.nuwa import DTYPE, DTYPE_LIST, DEVICE, nmode_matricize, multinomial, svd_random, construction_polynomial

from tenq.optim.optim_btree import HT_FBR_Optim_Btree
from tenq.nuwa.util_cuda import construction_polynomial_cuda
from .node import *


class HT_FBR_Optim_Btree_dist(HT_FBR_Optim_Btree):

    def __init__(self,
                 k: Union[dict, int],
                 shape: Union[tuple, torch.Tensor, torch.Size],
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
                 dtype: torch.dtype = DTYPE,
                 devices: None = None,
                 workers: List[str] = None,
                 cuda_kernel: bool = False,
                 *args,
                 **kwargs):

        self._rnodes = []

        super(HT_FBR_Optim_Btree, self).__init__(k=k,
                                                 shape=shape,
                                                 kernel=kernel,
                                                 mode=mode,
                                                 initialisation=initialisation,
                                                 init_rate=init_rate,
                                                 activation=activation,
                                                 BN=BN,
                                                 LN=LN,
                                                 name="HT-FBR_Optim_Btree_dist",
                                                 device=device,
                                                 dtype=dtype,
                                                 cuda_kernel=cuda_kernel,
                                                 )

        if quad is not None:
            assert len(quad) == len(
                shape), "'quad' should be a list whose length is equal to the dimension of 'shape'"

        self.DO_rate = DO_rate
        self.poly = poly
        self.deg = deg
        self.quad = quad

        self.workers = workers
        self.devices = devices

    def get_rnodes(self):
        return self._rnodes

    @staticmethod
    def _init_factors(rnode: RemoteModule,
                      k: torch.Tensor | int, shape: int | torch.Tensor,
                      A: torch.Tensor = None,
                      random_p: int = 10,
                      dtype=DTYPE,
                      worker=None,
                      device="cpu"):

        """
        Initialise the factors of the btree.

        The factors are initialized randomly as matrices.

        First, generate a multinomial random matrix; its mean and std are randomly initialized. Then, this matrix is
         SVD and finally only the left factor of SVD is stocked.

        :param A: np.ndarray, None by default. Target tensor to be optimised.
        :param random_p: int, 10 by default. Random factor of randomised SVD
        :param random_c:
        :return: None
        """
        assert worker is not None, "worker cannot be None"
        assert device is not None, "device cannot be None"

        if rpc.rpc_sync(worker, remote_is_leaf, args=(rnode.module_rref,)):

            if A is not None:
                raise NotImplementedError
                # I_t = rnode.get_buffer("mode")
                # A_t = nmode_matricize(A, I_t)
                # U_t, S, VH = svd_random(A_t, k, random_p, full_matrices=False)
                # rnode.update_parameter({"U_t": U_t.to(dtype=dtype, device=device)})
                # rnode.update_buffer({"rank": torch.tensor(U_t.shape[1])})
            else:
                if shape >= k:
                    random_matrix = multinomial(shape, k, dtype=dtype, device=device)
                    U_t, S, VH = svd_random(random_matrix, k, random_p, full_matrices=True)
                    rpc.rpc_sync(worker, remote_update_buffer,
                                 args=(rnode.module_rref, {"U_t": U_t.to(dtype=dtype, device=device)}))
                    rpc.rpc_sync(worker, remote_update_buffer,
                                 args=(rnode.module_rref, {"rank": torch.tensor(U_t.shape[1])}))


                else:
                    random_matrix = multinomial(k, shape, dtype=dtype, device=device)
                    U_t, S, VH = svd_random(random_matrix, k, random_p, full_matrices=True)
                    rpc.rpc_sync(worker, remote_update_buffer,
                                 args=(rnode.module_rref, {"U_t": U_t[:shape, :].to(dtype=dtype, device=device)}))
                    rpc.rpc_sync(worker, remote_update_buffer,
                                 args=(rnode.module_rref, {"rank": torch.tensor(U_t.shape[1])}))

    @staticmethod
    def _init_weights(rnode: RemoteModule,
                      k: int | torch.Tensor,
                      k_l: int | torch.Tensor,
                      k_r: int | torch.Tensor,
                      shape_l: int | torch.Tensor,
                      shape_r: int | torch.Tensor,
                      initialisation: str,
                      init_rate: float,
                      dtype: torch.dtype = DTYPE,
                      device: str = "cpu",
                      worker=None):

        """
        Initial B_t in Btree.

        :return: None
        :example:

        rank_l = node.get_left().get_buffer("rank")
        rank_r = node.get_right().get_buffer("rank")
        shape_l = node.get_left().get_buffer("shape")[0]
        shape_r = node.get_right().get_buffer("shape")[0]

        initialisation = btree.initialisation
        init_rate = btree.init_rate
        """
        assert device is not None, "device cannot be None"
        assert worker is not None, "worker cannot be None"

        # Root node
        if rpc.rpc_sync(worker, remote_is_root, args=(rnode.module_rref,)):

            if initialisation == "xavier_normal":
                sigma = (2 / (k_l * k_r * 1)) ** 0.5
                B_t = torch.normal(0, sigma, size=(k_l * k_r, 1), dtype=dtype,
                                   device=device) * init_rate
            elif initialisation == "xavier_uniform":
                sigma = (6 / (k_l * k_r * 1)) ** 0.5
                B_t = torch.empty((k_l * k_r, 1), dtype=dtype, device=device).uniform_(-sigma, sigma) * init_rate
            elif initialisation == "rankwise":
                B_t = torch.randn(k_l * k_r, 1) * (1 / (k_l * k_r)) ** 0.5 * init_rate
            elif initialisation == "none":
                B_t = torch.ones((k_l * k_r, 1)) / (k_l * k_r) * init_rate
            else:
                raise Exception("Initialisation method is not supported!")

            rpc.rpc_sync(worker, remote_update_parameter,
                         args=(rnode.module_rref, {"B_t": B_t.to(dtype=dtype, device=device)}))
            rpc.rpc_sync(worker, remote_update_buffer,
                         args=(rnode.module_rref, {"rank": torch.tensor(1)}))


        # Inner node
        elif rpc.rpc_sync(worker, remote_is_inner, args=(rnode.module_rref,)):
            if initialisation == "xavier_normal":
                sigma = (2 / (k_l * k_r * k)) ** 0.5
                B_t = torch.normal(0, sigma, size=(k_l * k_r, k), dtype=dtype,
                                   device=device) * init_rate
            elif initialisation == "xavier_uniform":
                sigma = (6 / (k_l * k_r * k)) ** 0.5
                B_t = torch.empty((k_l * k_r, k), dtype=dtype, device=device).uniform_(-sigma, sigma) * init_rate
            elif initialisation == "rankwise":
                B_t = torch.randn(k_l * k_r, k) * (1 / (k_l * k_r)) ** 0.5 * init_rate
            elif initialisation == "none":
                B_t = torch.ones((k_l * k_r, k), dtype=dtype, device=device) / (
                        k_l * k_r * k) * init_rate
            else:
                raise Exception("Initialisation method is not supported!")

            rpc.rpc_sync(worker, remote_update_parameter,
                         args=(rnode.module_rref, {"B_t": B_t.to(dtype=dtype, device=device)}))
            rpc.rpc_sync(worker, remote_update_buffer,
                         args=(rnode.module_rref, {"rank": k}))

    @staticmethod
    def _remote_polynomial(rnode: RemoteModule,
                           poly: str,
                           deg: int = 3,
                           quad: torch.Tensor | list = None,
                           dtype: torch.dtype = DTYPE,
                           device: torch.device | str = DEVICE,
                           worker=None,
                           cuda_kernel: bool = False):
        """
        Calculate polynomials of U_t in the target node with given coordinates or no coordinate by using numpy poly_fit.

        :param node: Node
        :param poly_fit: function, np.Polynomial's fit function
        :param deg: int, degree of the polynomial
        :param quad: coordinates for an interpolation.
        :param dtype: type, dtype of data
        :param device:

        :return: None
        """

        ############### leaves and inner

        if rpc.rpc_sync(worker, remote_is_leaf, args=(rnode.module_rref,)):
            U_t = rpc.rpc_sync(worker, remote_get_buffer, args=(rnode.module_rref, "U_t"))
            # update d: dimension 1 of U_t for polynomial reconstruction

            mode = rpc.rpc_sync(worker, remote_get_buffer, args=(rnode.module_rref, "mode"))
            # polynomial interpolation of U_t
            if quad is not None:
                quad_node = torch.as_tensor(quad[mode[0]]).to(dtype=dtype, device=device)
            else:
                quad_node = torch.linspace(0, U_t.shape[0] - 1, U_t.shape[0], dtype=dtype, device=device)

            U_c = (construction_polynomial_cuda if cuda_kernel
                   else construction_polynomial)(U_t=U_t, poly=poly, deg=deg, quad=quad_node, dtype=dtype)

            rpc.rpc_sync(worker, remote_update_buffer,
                         args=(rnode.module_rref, {"quad": quad_node.type(dtype).to(device),
                                                   "U_c": U_c.type(dtype).to(device)}))
            rpc.rpc_sync(worker, remote_clean_buffer, args=(rnode.module_rref, "U_t"))

    def init_remote(self):
        assert self.workers is not None, "workers cannot be None"

        # remote_forward = self.kernel.__dict__.get("remote_forward")
        # remote_forward = remote_forward.__func__
        # setattr(Node, "forward", remote_forward)

        for node_id in self.get_ids().tolist():
            node = self.get_nodes(node_id)
            worker = self.workers[node_id % len(self.workers)]

            rnode = RemoteModule(
                f"{worker}",
                RemoteNode,
                args=(node.id, node.parent, node.left, node.right),
                kwargs={"buffer": {"mode": node.get_buffer("mode")}}
            )

            setattr(self, f"rnode{node_id}", rnode)
            self._rnodes.append(rnode)

    def init_factors(self, A: torch.Tensor = None):
        rnodes = self.get_rnodes()
        if not rnodes:
            return super().init_factors(A)
        futures = []

        for node_id in self.get_leaves().tolist():
            worker = self.workers[node_id % len(self.workers)]
            device = self.devices[node_id % len(self.devices)]
            rnode = rnodes[node_id]

            future = rpc.rpc_sync(worker, self._init_factors, kwargs={"rnode": rnode,
                                                                      "k": self.k[node_id],
                                                                      "shape": int(self.shape[node_id][0]),
                                                                      "A": A,
                                                                      "dtype": self.dtype,
                                                                      "device": device,
                                                                      "worker": worker})
            futures.append(future)

        # wait_all(futures)

    def init_weights(self):
        rnodes = self.get_rnodes()
        if not rnodes:
            return super().init_weights()

        futures = []
        for node_id in self.get_non_leaf().tolist():
            worker = self.workers[node_id % len(self.workers)]
            device = self.devices[node_id % len(self.devices)]
            rnode = rnodes[node_id]

            future = rpc.rpc_async(worker, self._init_weights, kwargs={"rnode": rnode,
                                                                      "k": self.k[node_id],
                                                                      "k_l": self.k[self.get_left(node_id)],
                                                                      "k_r": self.k[self.get_right(node_id)],
                                                                      "shape_l": int(self.shape[self.get_left(node_id)][0]),
                                                                      "shape_r": int(self.shape[self.get_right(node_id)][0]),
                                                                      "initialisation": self.initialisation,
                                                                      "init_rate": self.init_rate,
                                                                      "dtype": self.dtype,
                                                                      "device": device,
                                                                      "worker": worker})
            futures.append(future)

        wait_all(futures)

    def init_kernel(self):
        return

    def construct_poly(self):
        assert self.poly is not None, f"The poly must be defined!"
        assert self.quad is not None, f"The quad must be defined!"
        assert self.deg is not None, f"The deg must be defined!"
        rnodes = self.get_rnodes()

        futures = []

        if self.poly != "none":
            for node_id in self.get_leaves().tolist():
                worker = self.workers[node_id % len(self.workers)]
                device = self.devices[node_id % len(self.devices)]
                rnode = rnodes[node_id]

                future = rpc.rpc_async(worker, self._remote_polynomial, kwargs={"rnode": rnode,
                                                                       "poly": self.poly,
                                                                       "deg": self.deg[node_id],
                                                                       "quad": self.quad,
                                                                       "dtype": self.dtype,
                                                                       "device": device,
                                                                       "worker": worker,
                                                                       "cuda_kernel": self.cuda_kernel})
                futures.append(future)
            wait_all(futures)

    def init(self, A: torch.Tensor = None):
        assert self.shape is not None, f"The shape must be defined!"
        assert self.k is not None, f"The k must be defined!"

        start = time.time()
        self.init_remote()
        finish = time.time()
        print("Initial remote time: ", finish - start)

        start = time.time()
        self.init_factors()
        finish = time.time()
        print("Initial factors time: ", finish - start)

        start = time.time()
        self.construct_poly()
        finish = time.time()
        print("Initial construct poly time: ", finish - start)

        start = time.time()
        self.init_weights()
        finish = time.time()
        print("Initial weights time: ", finish - start)



    def forward(self, feature: torch.Tensor):

        rnodes = self.get_rnodes()
        outputs = [None for _ in range(len(rnodes))]

        for node_id in self.get_ids().flip(0).tolist():

            rnode = rnodes[node_id]

            left, right = self.get_left(node_id), self.get_right(node_id)

            if left > -1:
                U_l = outputs[left]
            else:
                U_l = None
            if right > -1:
                U_r = outputs[right]
            else:
                U_r = None

            async_output = rnode.forward_async(feature=feature,
                                               U_l=U_l.wait() if U_l is not None else None,
                                               U_r=U_r.wait() if U_r is not None else None,
                                               activation=self.activation,
                                               BN=self.BN,
                                               LN=self.LN,
                                               DO_rate=self.DO_rate,
                                               poly=self.poly,
                                               dtype=self.dtype,
                                               cuda_kernel=self.cuda_kernel)

            output = async_output

            if self.is_root(node_id):
                return output.wait()
            else:
                outputs[node_id] = output
        return None

    def predict(self, feature: torch.Tensor):


        return NotImplementedError()
