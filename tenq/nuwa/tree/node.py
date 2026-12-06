from __future__ import annotations

from typing import Any, Callable

import torch
from torch import nn
from typing_extensions import Union, List, Optional

from .task import Task, NodeTask
from ..util import DTYPE


class Node(nn.Module):
    BUFFER_KEY = ["mode", "index", "shape", "A_t", "U_t", "quad", "coor", "U_c", "rank", "epsilon", "B_index", "B_value", "B_t_grad", "deg", "A_h"]
    PARAM_KEY = ["B_t", "grad_0",  "U_t_BN", "LN", "U_t_s", "kron_prod", "BN"]

    def __init__(self,
                 id: int = -1,
                 parent: int = -1,
                 children: torch.Tensor | None = None,
                 node_task: NodeTask | None = None,
                 buffer: dict | None = None,
                 param: dict | None = None,
                 dtype=DTYPE):

        """
        Node in binary tree has maximum 2 children: left and right, it can have only one parent. A node can be
        distributed a task or node_task.

        :param parent: Node, None by default, parent node, None if it's a root node
        :param node_task: None by default, NodeTask, node task to run
        :local _cache: dict, None by default, saved cache.
                        It stocks all the necessary cache during HT and reconstruction.
        """

        super().__init__()
        self.id = id
        self.parent = parent
        self.child_ids = children
        self.node_task = node_task

        self.param = param
        self.buffer = buffer
        self.dtype = dtype

    @property
    def id(self) -> int:
        return self._id

    @id.setter
    def id(self, id: int):
        self._id = int(id)

    @property
    def parent(self):
        return self._parent

    @parent.setter
    def parent(self, parent: int):
        self._parent = int(parent)

    @property
    def child_ids(self):
        return self._child_ids

    @child_ids.setter
    def child_ids(self, children: torch.Tensor):
        if children is None:
            self._child_ids = torch.tensor([-1])
            return

        assert isinstance(children, torch.Tensor), "children should be torch.Tensor"
        assert children.ndim == 1, "children should have 1 dimension"
        assert len(children) == len(torch.unique(children)), "children should have no duplicate elements"
        self._child_ids = children

    @property
    def node_task(self) -> Optional[Task]:
        return self._node_task

    @node_task.setter
    def node_task(self, node_task):
        self._node_task = node_task

    @property
    def buffer(self):
        return {**self._buffers, **{key: value for key, value in self._modules.items() if key in self.BUFFER_KEY}}

    @buffer.setter
    def buffer(self, buffer: dict):
        if buffer is None:
            self.clean_buffer()
        elif isinstance(buffer, dict):
            for key in buffer.keys():
                if key not in self.BUFFER_KEY:
                    raise KeyError
            self.clean_buffer()
            self.update_buffer(buffer)
        else:
            raise TypeError("buffer should be a dict")

    @property
    def param(self):
        return {**self._parameters, **{key: value for key, value in self._modules.items() if key in self.PARAM_KEY}}

    @param.setter
    def param(self, param: dict):
        if param is None:
            self.clean_param()
        elif isinstance(param, dict):
            for key in param.keys():
                if key not in self.PARAM_KEY:
                    raise KeyError
            self.clean_param()
            self.update_param(param)
        else:
            raise TypeError("params should be a dict")

    def update_buffer(self, _buffer: dict) -> None:
        """
        Update node cache. The cache to stock must in dict.
        :param _cache: dict
        :return: None
        """
        for key, value in _buffer.items():
            assert key in self.BUFFER_KEY, "the buffer should be in Node.BUFFER_KEY"
            if isinstance(value, nn.Module):
                if key in self._buffers:
                    delattr(self, key)
                self.add_module(key, value)
            else:
                if key in self._modules:
                    delattr(self, key)
                self.register_buffer(key, value if isinstance(value, torch.Tensor) else torch.as_tensor(value))

    def get_id(self):
        return self.id

    def get_buffer(self, key: str = None) -> Any:
        """
        There are several keywords exist, as
        mode: the mode of the node
        A_t: temporary saved reshaped tensor A with respect to mode. It will be deleted during HT.
        U_t: The left Singular vector of A_t. Stocked
        rank: rank of U_t
        epsilon: Singular value of A_t.
        U_c: Fitted polynomial of U_t used in HT-FBR
        U_t_ori: The copy of U_t in HT-FBR. The U_t will be deleted while U_c is generated
        U_t_rec: Reconstructed U_t from U_c by interpolation
        B_t: Transfer tensor or matrix
        shape: The shape of tensor

        :param key: str, None by default, the key of the cache in _cache dictionary
        :return: Any. The value with respect of the key
        """
        if key is not None:
            assert key in self.BUFFER_KEY, "Key not available. Check node.BUFFER_KEY"
            if key in self.buffer.keys():
                return self.buffer[key]
            else:
                raise KeyError
        else:
            return self.buffer

    def clean_buffer(self, key=None):
        """
        Clear cache in the node. If no key given, clear all caches.

        :param key: Any, key of cache dictionary
        :return: None
        """

        if key is not None:
            delattr(self, key)
        else:
            for name in list(self.buffer.keys()):
                delattr(self, name)

    def update_param(self, param: dict, requires_grad: bool = True) -> None:
        """
        Update node cache. The cache to stock must in dict.
        :param _cache: dict
        :return: None
        """

        for key, value in param.items():
            assert key in self.PARAM_KEY, "the parameter should be in Node.PARAM_KEY"
            if isinstance(value, nn.Module):
                self.add_module(key, value)
            else:
                if not isinstance(value, nn.Parameter):
                    value = nn.Parameter(torch.as_tensor(value), requires_grad=requires_grad)
                self.register_parameter(key, value)

    def get_param(self, key: str = None) -> Any:
        """
        There are several keywords exist, as
        mode: the mode of the node
        A_t: temporary saved reshaped tensor A with respect to mode. It will be deleted during HT.
        U_t: The left Singular vector of A_t. Stocked
        rank: rank of U_t
        epsilon: Singular value of A_t.
        U_c: Fitted polynomial of U_t used in HT-FBR
        U_t_ori: The copy of U_t in HT-FBR. The U_t will be deleted while U_c is generated
        U_t_rec: Reconstructed U_t from U_c by interpolation
        B_t: Transfer tensor or matrix
        shape: The shape of tensor

        :param key: str, None by default, the key of the cache in _cache dictionary
        :return: Any. The value with respect of the key
        """
        if key is not None:
            assert key in self.PARAM_KEY, "Key not available. Check node.PARAM_KEY"
            if key in self.param.keys():
                return self.param[key]
            else:
                raise KeyError
        else:
            return self.param

    def get_param_number(self):
        num = 0
        for param in self.parameters():
            num += param.numel()
        return num

    def clean_param(self, key=None):
        """
        Clear cache in the node. If no key given, clear all caches.

        :param key: Any, key of cache dictionary
        :return: None
        """
        if key is not None:
            delattr(self, key)
        else:
            for name in list(self.param.keys()):
                delattr(self, name)

    def set_parent(self, parent: int):
        self.parent = parent

    def add_child(self, child: int):
        if len(self.child_ids) == 1 and self.child_ids[0] == -1:
            self.child_ids[0] = child
        else:
            children = torch.cat([self.child_ids, torch.tensor([child])])
            assert len(children) == len(torch.unique(children)), "children should have no duplicate elements"
            self.child_ids = children
        self.child_ids = torch.sort(self.child_ids).values

    def set_children(self, children: torch.Tensor):
        self.child_ids = children

    def is_leaf(self) -> bool:
        """
        Return True if node is a leaf(no child node)
        Else return False

        :return: bool
        """
        return bool(len(self._child_ids) == 1 and self._child_ids[0] == -1)

    def is_root(self) -> bool:
        """
        Return true if node has no parent

        :return: bool
        """
        return self._parent == -1

    def is_inner(self) -> bool:
        """
        Return true if node has child and its parent is not None

        :return: bool
        """
        return not self.is_root() and not self.is_leaf()

    def start_node_task(self) -> Any:
        """
        When node starts a node_task, it always parses itself to task.
        Task receives it and can do some node operations. Use start_task
        if no need.

        :return: Any, returns of node_task
        """
        assert self.node_task is not None, "node_task should not be None"
        return self.node_task.start(self)


class BNode(Node):

    def __init__(self,
                 id: int = -1,
                 parent: int = -1,
                 left: int = -1,
                 right: int = -1,
                 node_task: NodeTask = None):

        children = torch.tensor([left, right])
        super().__init__(id=id, parent=parent, children=children, node_task=node_task)

    @property
    def child_ids(self):
        return self._child_ids

    @child_ids.setter
    def child_ids(self, children):

        assert len(children) <= 2, "BNode children should have maximum two elements"
        self._child_ids = children

    @property
    def left(self):
        return int(self.child_ids[0])

    @left.setter
    def left(self, left: int):
        self.child_ids[0] = left

    @property
    def right(self):
        return int(self.child_ids[1])

    @right.setter
    def right(self, right: int):
        self.child_ids[1] = right

    def get_left(self) -> int:
        return self.left

    def get_right(self) -> int:
        return self.right

    def set_left(self, left: int):
        self.left = left

    def set_right(self, right: int):
        self.right = right

    def add_child(self, child: int):
        if self.left == -1 and self.right == -1:
            self.left = child
        elif self.left != -1 and self.right == -1:
            self.right = child
        else:
            raise ValueError("Left or right should not be all None")

    def is_leaf(self) -> bool:
        """
        Return True if node is a leaf(no child node)
        Else return False

        :return: bool
        """
        return self.left == -1 and self.right == -1

    def is_root(self) -> bool:
        """
        Return true if node has no parent

        :return: bool
        """
        return self.parent == -1

    def is_inner(self) -> bool:
        """
        Return true if node has child and its parent is not None

        :return: bool
        """
        return not self.is_root() and not self.is_leaf()
