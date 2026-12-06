import time
from collections import defaultdict
from typing import List, Union, Optional, Any

import torch
from matplotlib import pyplot as plt

from ..nuwa import BNode, NodeTask, Btree, avail_poly
from .util import node_construction_FBR, node_reconstruction_FBR

from ..nuwa import  svd, m_m_m, svd_random, t_m_m, DTYPE
from ..nuwa.util_cuda import svd_cuda, m_m_m_cuda, svd_random_cuda, t_m_m_cuda


class HT_Btree(Btree):
    def __init__(self,
                 k: dict | int,
                 A: Optional[torch.Tensor] = None,
                 mode: dict | None = None,
                 poly: str = "none",
                 deg: dict | int = 3,
                 quad: Union[torch.Tensor, list] = None,
                 dim: int | None = None,
                 device="cpu",
                 dtype: torch.dtype = DTYPE,
                 cuda_kernel: bool = False):
        """
        HT_Btree contains many functions relate to HTD and HT-FBR. HT_Btree provides support for saving HT tree and
        development for them.

        """

        assert poly in avail_poly(), f"the poly should be one of the following:{avail_poly().keys()}"


        super().__init__(dim=len(A.shape) if dim is None else dim, dtype=dtype)
        self._buffer = {"shape": None, "poly": None, "tensor_shape": None, "device": "cpu", "model": None}
        self.k = k
        self.A = A
        self.mode = mode
        self.poly = poly
        self.deg = deg
        self.quad = quad
        self.device = device
        self.cuda_kernel = cuda_kernel

        HT_Btree.init(self)

    @property
    def A(self):
        return self._A

    @A.setter
    def A(self, A):
        self._A = A

    @property
    def k(self):
        return self._k

    @k.setter
    def k(self, k):
        if isinstance(k, dict):
            self._k = k
        elif isinstance(k, int):
            k_list = {}
            for id in self.get_ids().tolist():
                k_list[id] = k
            self._k = k_list
        else:
            raise TypeError("k should be int or dict")

    @property
    def deg(self):
        return self._deg

    @deg.setter
    def deg(self, deg):
        if isinstance(deg, dict):
            self._deg = deg
        elif isinstance(deg, int):
            deg_list = {}
            for id in self.get_ids().tolist():
                deg_list[id] = deg
            self._deg = deg_list
        else:
            raise TypeError("deg should be int or dict")

    @property
    def poly(self):
        return self._poly

    @poly.setter
    def poly(self, poly):
        self._poly = poly

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, mode: None | dict = None):
        def create_mode_list(node: BNode, dim: int, mode_list: List | List[None]):
            """
            Initialize mode of node by dim of the tensor

            :param node: Node
            :param dim: int, dimension of the tensor
            :return: None
            """

            """ root"""

            # 0. initial root's param
            if node.is_root():
                mode = torch.arange(dim)
                node.update_buffer({"mode": mode})
                mode_list[node.get_id()] = mode

            # 0.initial non-root's param
            else:
                mode = mode_list[node.id]
                node.update_buffer({"mode": mode})

            length = int(mode.numel())
            if length == 1:
                return mode_list
            else:
                if length % 2 != 0:
                    mode_list[node.get_left()] = mode[: length // 2 + 1]
                    mode_list[node.get_right()] = mode[length // 2 + 1:]
                else:
                    mode_list[node.get_left()] = mode[: length // 2]
                    mode_list[node.get_right()] = mode[length // 2:]
            return mode_list

        if mode is None:
            dim = self.dim
            mode_list = [None for _ in range(len(self.get_nodes()))]
            for i, node in enumerate(self.nodes):
                mode_list = create_mode_list(node=node, dim=dim, mode_list=mode_list)
            self._mode = mode_list
        else:
            self._mode = mode


    def init_rank(self):
        def node_init_rank(node, rank:dict):
            if isinstance(rank, dict):
                node_rank = rank[node.get_id()]
                node.update_buffer({"rank": node_rank})
            else:
                raise TypeError("rank should be int or dict")

        self.distribute_task(NodeTask(node_init_rank, self.k), start_node_task=True)

    def init_deg(self):
        def node_init_deg(node, deg: dict):
            if node.is_leaf():
                if isinstance(deg, dict):
                    node_deg = deg[node.get_id()]
                    node.update_buffer({"deg": node_deg})
                else:
                    raise TypeError("deg should be int or dict")
        if self.poly is not None:
            self.distribute_task(NodeTask(node_init_deg, self.deg), start_node_task=True)

    def init_mode(self) -> None:
        """
        Initial the node mode in each node. The node mode is initialized priori the left node.
        For example, if node mode of parent node is [0, 1, 2], then the left child node mode is [0, 1] and
        right node mode is therefore [2].

        :return: None
        """
        def node_init_mode_custom(node, mode:dict):
            node_mode = mode[node.get_id()]
            node.update_buffer({"mode": node_mode})

        self.distribute_task(NodeTask(node_init_mode_custom, self.mode), start_node_task=True)


    def init(self):
        self.init_rank()
        self.init_deg()
        self.init_mode()

    def get_singular_value_list(self) -> list:
        """
        Return a singular value list contains all the singular values in each level.
        The Nth element of the list is the ensemble of singular values in each layer of tree.

        :return: singular_value_list: list. List of size l same as the depth of tree. [] at 0th element.
        """
        def node_get_singular_value(node: BNode) -> Any | None:
            if node.is_inner() or node.is_leaf():
                assert node.get_buffer("epsilon") is not None, "error in getting singular value. No epsilon founded. " \
                                                               "Need to first initiate a HT_Btree and call hsvd()"
                return node.get_buffer('epsilon')
            elif node.is_root():
                return None

        singular_value_list  = self.distribute_task(NodeTask(node_get_singular_value), start_node_task=True, sequence="root_to_leaves")
        return singular_value_list

    def get_singular_value_proportion(self) -> list:
        """
        Return a singular value cumulative proportion list.
        The Nth element of the list is the ensemble of singular values' proportion in each layer of tree.

        :return: singular_value_proportion_list: list
        """

        def node_get_singular_value_proportion(node: BNode) -> Any | None:
            if node.is_inner() or node.is_leaf():
                assert node.get_buffer("epsilon") is not None, "error in getting singular value. No epsilon founded. " \
                                                               "Need to first initiate a HT_Btree and call hsvd()"
                epsilon = node.get_buffer('epsilon')
                return torch.cumsum(epsilon, dim=0) / torch.sum(epsilon)
            elif node.is_root():
                return None

        singular_value_proportion_list = self.distribute_task(NodeTask(node_get_singular_value_proportion), start_node_task=True, sequence="root_to_leaves")
        return singular_value_proportion_list

    def get_total_rank(self) -> int:
        """
        Count the total used node rank from a decomposed binary tree.

        :param tree: tree
        :return total_rank: int, total node rank
        """

        def node_count_rank(node: BNode) -> int:
            if node.is_root():
                return 0
            else:
                rank = node.get_buffer("rank")
                return rank

        total_rank = self.distribute_task(NodeTask(node_count_rank),
                                          sequence="leaves_to_root", start_node_task=True, collective="sum")
        return int(total_rank)

    def get_total_params(self) -> int:
        """
        Get the total number of parameters in the tree.
        Count all the size of B_t and U_t

        :return: total_params: int, total params in the binary tree
        """

        def node_get_params(node: BNode) -> None:

            return node.get_param()

        total_params = self.distribute_task(NodeTask(node_get_params),
                                            sequence="leaves_to_root", start_node_task=True)
        return total_params


    def get_total_params_number(self):
        def node_get_params_number(node: BNode) -> int:
            count = 0
            for param in node.parameters():
                count += param.numel()
            return count

        return self.distribute_task(NodeTask(node_get_params_number), sequence="leaves_to_root", start_node_task=True,
                                    collective="sum")

    def print_total_rank(self) -> None:
        """
        Count the total used node rank from a decomposed binary tree.

        :param tree: tree
        :return total_rank: int, total node rank
        """

        def node_count_rank(node: BNode) -> int:
            print(node.get_buffer("mode"), ":", node.get_buffer("rank"))
            rank = node.get_buffer("rank")
            return rank

        print("####### rank list #######")
        total_rank = self.distribute_task(NodeTask(node_count_rank),
                                          sequence="leaves_to_root", start_node_task=True, collective="sum")
        print("total rank:", total_rank)

    def print_total_params(self) -> None:
        """
        Get the total number of parameters in the tree.
        Count all the size of B_t and U_t

        :return: total_params: int, total params in the binary tree
        """

        def node_count_params(node: BNode) -> None:
            count = 0
            for param in node.parameters():
                count += param.numel()
            print(node.get_buffer("mode"), ":", count)

        print("####### param list #######")
        self.distribute_task(NodeTask(node_count_params, ),
                             sequence="leaves_to_root", start_node_task=True)
        print("total params:", self.get_total_params_number())

    @staticmethod
    def SVD_nodewise(node: BNode,
                     A: Union[torch.Tensor],
                     k: dict,
                     random_SVD: bool,
                     random_p: int,
                     full_SVD: bool,
                     dtype=DTYPE,
                     cuda_kernel: bool = False) -> None:
        """
        Calculate SVD of A_t on each node and save top k columns
        of U_t: the left singular vector of A_t.

        CLear A_t and U_t inside inner

        :param node: Node
        :param k: tuple, node rank of each node
        :param dtype: type, dtype while calculation
        :param random_SVD: bool, if use randomised SVD instead of torch direct SVD method
        :param random_p: int, randomised SVD parameter. It's the size of the random factor matrix for computing randomised
                SVD
        :param full_SVD: bool, torch SVD parameter. If SVD a full matrix. See torch.linalg.svd documentation for details

        :return: None
        """
        ############### leaves and inner
        if node.is_leaf() or node.is_inner():
            assert node.get_buffer("mode") is not None, "Could not find 'mode' param in node's cache."
            rank = int(node.get_buffer("rank"))

            # Define I_t and I_t_p
            dim = len(A.shape)
            I_t = node.get_buffer("mode").tolist()
            I_t_p = [i for i in list(range(dim)) if i not in I_t]
            shape0 = int(torch.tensor(A.shape)[I_t].prod())
            shape1 = int(torch.tensor(A.shape)[I_t_p].prod())
            for i in range(len(I_t)):
                A = torch.movedim(A, I_t[-1], 0)
            # A_t
            A_t = A.reshape((shape0, shape1)).to(dtype)

            # SVD
            start = time.time()
            if random_SVD:
                U_t, S, VH = (svd_random_cuda if cuda_kernel else svd_random)(A_t, rank, random_p, full_matrices=full_SVD)
            else:
                U_t, S, VH = (svd_cuda if cuda_kernel else svd)(A_t, full_matrices=full_SVD)
                U_t = U_t[:, :rank].to(dtype)
            finish = time.time()
            # print("SVD: ", node.get_cache('mode'), finish - start)

            # update U_t, rank and singular value
            node.update_buffer({"epsilon": S.to(dtype)})
            node.update_buffer({"U_t": U_t.to(dtype)})
            node.update_buffer({"rank": U_t.shape[1]})

        ############### root
        if node.is_root():
            A = A.to(dtype)
            node.update_buffer({"U_t": A})
            node.update_buffer({"rank": 0})

    @staticmethod
    def construct_B_t(node: BNode, U_tl, U_tr, dtype, cuda_kernel: bool = False):
        mmm = m_m_m_cuda if cuda_kernel else m_m_m

        ############### inner
        if node.is_inner():
            U_t = node.get_buffer("U_t")
            # calculate B_t
            start = time.time()
            B_t = mmm(U_t, U_tl, U_tr).to(dtype)
            node.update_param({"B_t": B_t.to(dtype)}, requires_grad=False)
            finish = time.time()
            # print("m_m_m: ", node.get_cache('mode'), finish - start)

        ############### root
        if node.is_root():
            U_t = node.get_buffer("U_t")

            start = time.time()
            B_t = mmm(U_t.reshape((-1, 1)), U_tl, U_tr).to(dtype)
            node.update_param({"B_t": B_t.to(dtype)}, requires_grad=False)
            finish = time.time()
            # print("m_m_m root: ", node.get_cache('mode'), finish - start)

    def decomposition(self,
                      random_SVD: bool = True,
                      random_p: int = 10,
                      full_SVD: bool = False):
        assert self.A is not None, "tensor A should not be None."

        # 3. calculate svd on each node
        self.distribute_task(
            NodeTask(self.SVD_nodewise,
                     A=self.A,
                     k=self.k,
                     random_SVD=random_SVD,
                     random_p=random_p,
                     full_SVD=full_SVD,
                     dtype=self.dtype,
                     cuda_kernel=self.cuda_kernel),
            sequence="leaves_to_root", start_node_task=True)

        for id in self.get_non_leaf().flip(0):
            node = self.get_nodes(int(id))
            U_tl = self.get_nodes(node.get_left()).get_buffer("U_t")
            U_tr = self.get_nodes(node.get_right()).get_buffer("U_t")
            self.construct_B_t(node, U_tl, U_tr, self.dtype, self.cuda_kernel)
            if not self.is_leaf(node.get_left()):
                self.get_nodes(node.get_left()).clean_buffer("U_t")
            if not self.is_leaf(node.get_right()):
                self.get_nodes(node.get_right()).clean_buffer("U_t")
            if node.is_root():
                self.get_nodes(node.get_id()).clean_buffer("U_t")

        # 4.1  polynomial all nodes
        if self.poly != "none":
            for id in self.get_leaves().tolist():
                node = self.get_nodes(id)
                node_construction_FBR(node=node, poly=self.poly, deg=self.deg[id], quad=self.quad, dtype=self.dtype, cuda_kernel=self.cuda_kernel)
        return self


    def reconstruction(self,
                       quad: Union[torch.Tensor, list] = None,
                       feature: Union[torch.Tensor, list, List[int]] = None) -> torch.Tensor:
        """
        Reconstruct tensor from factors and core tensor. Input a tree
        returns a vector of result

        :param btree: tree, a tree already HSVDed
        :param quad: interpolation quadrature points
        :param dtype: type, torch dtype

        :return: A_h: torch.Tensor, vectorised reconstructed tensor
        """

        tmm = t_m_m_cuda if self.cuda_kernel else t_m_m

        # node method
        def node_reconstruction(node: BNode,
                                feature,
                                U_tl,
                                U_tr,
                                dtype):
            """
            HTD, using U_t and B_t directly

            :param node:

            :return: A_h, torch.Tensor
            """

            ############### inner
            if node.is_inner():
                # reconstruction U_t from B_t, U_l and U_r

                B_t = node.get_param("B_t")

                start = time.time()
                U_t = torch.zeros((U_tl.shape[0] * U_tr.shape[0], B_t.shape[0]), dtype=dtype, device=B_t.device)
                feature = torch.arange(U_tl.shape[0] * U_tr.shape[0] * B_t.shape[0], device=B_t.device)
                U_t = tmm(feature, B_t, U_tl, U_tr, U_t)

                finish = time.time()
                # print("tmm rec: ", node.get_cache('mode'), round(finish - start, 2), "s")
                node.update_buffer({"U_t": U_t.to(dtype)})

            ############### root
            if node.is_root():
                # reconstruction U_t from B_t, U_l and U_r

                B_t = node.get_param("B_t")

                if feature is not None:
                    start = time.time()
                    values = torch.zeros((feature.numel(), 1), dtype=dtype, device=B_t.device)
                    A_h = tmm(feature, B_t, U_tl, U_tr, values).reshape(-1, 1).to(dtype)
                    finish = time.time()

                    # print("tmm single entry: ", node.get_cache('mode'), round(finish - start, 2), "s")
                    node.update_buffer({"A_h": A_h})

                else:
                    start = time.time()
                    feature = torch.arange(U_tl.shape[0] * U_tr.shape[0], device=B_t.device)
                    values = torch.zeros((U_tl.shape[0] * U_tr.shape[0], 1), dtype=dtype, device=B_t.device)
                    A_h = tmm(feature, B_t, U_tl, U_tr, values).reshape((-1, 1)).to(dtype)
                    finish = time.time()
                    # print("tmm cut rec: ", node.get_cache('mode'), round(finish - start, 2), "s")

                    node.update_buffer({"A_h": A_h})
                return A_h

        ############### main task
        # 1. reconstruction A_c: chebyshev
        poly = self.poly
        if poly != "none":
            # Reconstruction with (U_c, B_t)
            node_reconstruction_FBR(self, poly, quad)

        dtype = self.dtype

        for id in self.get_non_leaf().flip(0):
            node = self.get_nodes(int(id))
            U_tl = self.get_nodes(node.get_left()).get_buffer("U_t")
            U_tr = self.get_nodes(node.get_right()).get_buffer("U_t")
            A_h = node_reconstruction(node=node, feature=feature, U_tl=U_tl, U_tr=U_tr, dtype=dtype)

        return A_h

    def draw(self):
        """
        Pretty-print a tree from parent-child dependencies.
        """

        def _print(node, prefix="", is_last=True):
            connector = "└── " if is_last else "├── "

            if "mode" in self._node_map[node].get_buffer().keys():
                mode = self._node_map[node].get_buffer("mode")

                print(prefix + connector + str(node) + ":" + str(mode))
            else:
                print(prefix + connector + str(node))

            children = children_map.get(node, [])
            for i, child in enumerate(children):
                last = (i == len(children) - 1)
                new_prefix = prefix + ("    " if is_last else "│   ")
                _print(child, new_prefix, last)

        # Build adjacency list
        root = self.get_root()
        children_map = defaultdict(list)
        for parent, child in self._edge.tolist():
            children_map[parent].append(child)

        # Print root separately (no connector)
        if "mode" in self._node_map[root].get_buffer().keys():
            print(f"{root}: {self._node_map[root].get_buffer('mode')}")
        else:
            print(f"{root}")
        children = children_map.get(root, [])
        for i, child in enumerate(children):
            _print(child, "", i == len(children) - 1)

    def draw_leaf(self, id:int, cols:int=5):
        assert int(id) in self.get_leaves().tolist(), "id should be a leaf"
        node = self._node_map[int(id)]
        U_t = node.get_buffer('U_t')
        plt.title(f"Node {id} first {cols} columns")
        for i in range(cols):
            plt.plot(U_t[:, i].cpu())
