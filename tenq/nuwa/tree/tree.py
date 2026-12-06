import pickle
import time
from collections import defaultdict, deque
from typing import Optional, List, Union, Any

import torch
from torch import nn

from .task import NodeTask

from .node import Node, BNode

from ..util import DTYPE


class Tree(nn.Module):
    NODECLASS = Node

    def __init__(self,
                 root: int = 0,
                 edge: torch.Tensor = None,
                 dtype=DTYPE,
                 cuda_kernel: bool = False):

        super().__init__()
        self.root = root
        self.edge = edge
        self.dtype = dtype
        self.cuda_kernel = cuda_kernel

        self.ids = None
        self.nodes = []
        self._node_map = {}
        self._id_to_index = {}
        self._dependency = None

        self._build()

    def _build(self):
        if not self.is_valid_root():
            raise ValueError(f"Invalid root: {self.root}")

        # --- adjacency list ---
        adj = {}
        for parent, child in self.edge.tolist():
            adj.setdefault(parent, []).append(child)

        # --- BFS (collect ids in Python list first) ---
        visited = set()
        queue = deque([self.root])
        ids_list = []

        while queue:
            node_id = queue.popleft()
            if node_id in visited:
                continue

            visited.add(node_id)
            ids_list.append(node_id)

            for child in adj.get(node_id, []):
                queue.append(child)

        self.ids = torch.tensor(ids_list, dtype=torch.int64)

        # --- create nodes + index mapping ---
        for idx, node_id in enumerate(ids_list):
            node = self.NODECLASS(id=int(node_id))
            self.nodes.append(node)
            self.add_module(f"node{node_id}", node)

            self._node_map[node_id] = node
            self._id_to_index[node_id] = idx

        # --- link nodes ---
        for parent_id, child_id in self.edge.tolist():
            if parent_id in self._node_map and child_id in self._node_map:
                parent_node = self._node_map[parent_id]
                child_node = self._node_map[child_id]

                parent_node.add_child(child_id)
                child_node.set_parent(parent_id)

    def is_valid_root(self) -> bool:
        if self.edge is None or len(self.edge) == 0:
            return False

        children = set(self.edge[:, 1].tolist())
        nodes = set(self.edge.flatten().tolist())

        return self.root in nodes and self.root not in children

    @property
    def ids(self) -> torch.Tensor:
        return self._ids

    @ids.setter
    def ids(self, ids: torch.Tensor) -> None:
        self._ids = torch.tensor([-1]) if ids is None else ids

    @property
    def root(self) -> int:
        return self._root

    @root.setter
    def root(self, root=-1) -> None:
        self._root = root

    @property
    def nodes(self) -> List[NODECLASS]:
        return self._nodes

    @nodes.setter
    def nodes(self, nodes: List[NODECLASS]) -> None:
        self._nodes = nodes

    @property
    def edge(self) -> torch.Tensor:
        return self._edge

    @edge.setter
    def edge(self, edge: torch.Tensor) -> None:
        if edge is None:
            self._edge = torch.tensor([-1])
        else:
            assert isinstance(edge, torch.Tensor), "edge must be torch.Tensor"
            assert edge.ndim == 2, "edge must have 2 dimensions"
            self._edge = edge

    @property
    def dependency(self) -> torch.Tensor:
        return self._dependency

    @dependency.setter
    def dependency(self, dependency: torch.Tensor) -> None:
        self._dependency = dependency

    @property
    def buffer(self) -> dict:
        return self._buffer

    @buffer.setter
    def buffer(self, buffer: dict) -> None:
        assert isinstance(buffer, dict), "buffer must be a dict"
        self._buffer = buffer

    def get_ids(self):
        return self.ids

    def get_edge(self):
        return self.edge

    def get_dependency(self):
        return self.dependency

    def get_root(self):
        return int(self._ids[0])

    def get_root_node(self):
        return self._nodes[0]

    def get_leaves(self) -> torch.Tensor:
        parents = torch.unique(self._ids)
        children = torch.unique(self._edge[:, 0])

        leaves = parents[~torch.isin(parents, children)]
        return leaves

    def get_leaves_node(self) -> list:
        return [self._node_map[int(i)] for i in self.get_leaves()]

    def get_interior(self) -> torch.Tensor:
        """
        Return interior nodes (nodes with children), excluding the root node,
        where the root is the first element of node_ids.
        """
        parents = torch.unique(self._edge[:, 0])
        root = self._ids[0]
        interior_nodes = parents[parents != root]
        return interior_nodes

    def get_interior_node(self) -> list:
        return [self._node_map[int(i)] for i in self.get_interior()]

    def get_non_leaf(self):
        ids = torch.unique(self.get_ids())
        return ids[~torch.isin(ids, self.get_leaves())]

    def get_non_leaf_node(self) -> list[Node | list[Node]]:
        return [self._node_map[int(i)] for i in self.get_non_leaf()]

    def get_nodes(self, id: int | list[int] = -1) -> list[NODECLASS] | NODECLASS:
        if isinstance(id, (list, tuple)) or (isinstance(id, torch.Tensor) and id.ndim > 0):
            return [self._node_map[int(i)] for i in id]
        elif isinstance(id, (int, torch.Tensor)):
            if id == -1:
                return self.nodes
            return self._node_map[int(id)]
        else:
            raise TypeError("id must be int or list")

    def get_children(self, id: int) -> list[int]:
        children_ids = [
            int(child)
            for parent, child in self.edge.tolist()
            if parent == int(id) and child >= 0
        ]
        return children_ids

    def get_parent(self, id: int) -> list[int]:
        for parent, child in self.edge.tolist():
            if child == int(id):
                return [int(parent)]
        return [-1]

    def get_height(self) -> int:
        """
        Compute the height of a tree given dependencies and root.
        Height = number of edges in the longest root-to-leaf path.
        """
        # Build adjacency list
        children_map = defaultdict(list)
        for parent, child in self._edge.tolist():
            children_map[parent].append(child)

        # DFS to compute height
        def dfs(node):
            if node not in children_map:
                return 0  # leaf node

            return 1 + max(dfs(child) for child in children_map[node])

        return dfs(self.get_root())

    def is_leaf(self, id):
        if int(id) in self.get_leaves().tolist():
            return True
        else:
            return False

    def is_root(self, id):
        if int(id) == self.get_root():
            return True
        else:
            return False

    def is_inner(self, id):
        if int(id) in self.get_interior().tolist():
            return True
        else:
            return False

    def get_nodes_at_level(self, level):
        """
        Return all node IDs at a given level (distance from root).
        """
        if level < 0:
            return torch.tensor([], dtype=torch.int64)

        # Build adjacency list
        children_map = defaultdict(list)
        for parent, child in self._edge.tolist():
            children_map[parent].append(child)

        # BFS
        queue = deque([(self.get_root(), 0)])
        result = []

        while queue:
            node, depth = queue.popleft()

            if depth == level:
                result.append(node)
            elif depth < level:
                for child in children_map.get(node, []):
                    queue.append((child, depth + 1))

        return torch.tensor(result, dtype=torch.int64)

    def get_depth(self, id):
        parent_map = {child: parent for parent, child in self.edge.tolist()}

        depth = 0
        current = int(id)

        while current != self.get_root():
            if current not in parent_map:
                raise ValueError(f"Node {id} is not connected to root {self.get_root()}")
            current = parent_map[current]
            depth += 1

        return depth

    def update_buffer(self, _buffer: dict) -> None:
        self.buffer.update(_buffer)

    def get_buffer(self, key: str = None) -> Any:
        if key is not None:
            return self._buffer[key]
        else:
            return self._buffer

    def clean_buffer(self, key=None):
        """
        Clear cache in the node. If no key given, clear all caches.

        :param key: Any, key of cache dictionary
        :return: None
        """
        if key is not None:
            self._buffer.pop(key)
        else:
            self._buffer = {}

    def distribute_task(self,
                        node_task: NodeTask = None,
                        start_node_task=False,
                        sequence: str = "leaves_to_root",
                        collective = "gather") -> Any:

        result_list: list = [None for _ in range(len(self.nodes))]

        assert sequence in ["leaves_to_root", "root_to_leaves"], "sequence should be in ['leaves_to_root', 'root_to_leaves']"
        assert collective in ["sum", "gather"]


        if sequence == "root_to_leaves":
            for i, node in enumerate(self.get_nodes()):
                if node_task is not None:
                    node.node_task = node_task
                    if start_node_task:
                        result = node.start_node_task()
                        result_list[i] = result

        if sequence == "leaves_to_root":
            for i, node in enumerate(self.get_nodes()[::-1]):
                if node_task is not None:
                    node.node_task = node_task
                    if start_node_task:
                        result = node.start_node_task()
                        result_list[i] = result

        if collective == "gather":
            return result_list
        elif collective == "sum":
            assert all(x is not None for x in result_list), "List contains None"
            return sum(result_list)


    def traverse(self, sequence="root-to-leaves"):

        if sequence not in ("root-to-leaves", "leaves-to-root"):
            raise ValueError(
                "sequence must be 'root-to-leaves' or 'leaf-to-root'"
            )

        visited = set()
        queue = deque([self.root])
        traversal = []

        while queue:
            node_id = queue.popleft()
            if node_id < 0:
                continue
            if node_id in visited:
                continue
            visited.add(node_id)
            node = self._node_map[node_id]
            traversal.append(node_id)
            for child_id in node.child_ids.tolist():
                if child_id >= 0:
                    queue.append(child_id)
        if sequence == "leaves-to-root":
            traversal.reverse()
        return traversal

    def start_node_task(self, sequence: str = "leaves_to_root") -> Any:
        """
        Start node's node task.

        :param sequence: str.
        :return: result: Any, result of the nodetask
        """
        result = self.distribute_task(start_node_task=True, sequence=sequence)
        return result

    def __repr__(self):
        return (
            f"Tree(root={self.root}, "
            f"nodes={self._ids.tolist()}, "
            f"edges={self._edge.tolist()})"
        )

    def draw(self):
        """
        Pretty-print a tree from parent-child dependencies.
        """
        # Build adjacency list
        root = self.get_root()
        children_map = defaultdict(list)
        for parent, child in self._edge.tolist():
            children_map[parent].append(child)

        def _print(node, prefix="", is_last=True):
            connector = "└── " if is_last else "├── "
            print(prefix + connector + str(node))

            children = children_map.get(node, [])
            for i, child in enumerate(children):
                last = (i == len(children) - 1)
                new_prefix = prefix + ("    " if is_last else "│   ")
                _print(child, new_prefix, last)

        # Print root separately (no connector)
        print(root)
        children = children_map.get(root, [])
        for i, child in enumerate(children):
            _print(child, "", i == len(children) - 1)

    def save(self, file: str = f'cache_{time.time()}') -> None:
        """
        Save binary tree into .btree file

        :param file: str, location of the file to save
        :return: None
        """
        file = file + ".btree"
        for node in self.nodes:
            node.node_task = None
        with open(file, 'wb+') as outfile:
            pickle.dump(self, outfile)

    @classmethod
    def load(cls, file_name: str):
        """
        Load btree from file.

        :param file_name: the position of saved tree.
        :return:
        """
        file = open(file_name, 'rb')
        tree = pickle.load(file)
        if (type(tree) == cls) or issubclass(type(tree), cls):
            return tree
        else:
            raise ValueError("The loaded file is not a valid btree")


class Btree(Tree):
    NODECLASS = BNode

    def __init__(self,
                 dim: int,
                 sequence: str = "breadth_first",
                 dtype: torch.dtype = DTYPE):

        assert sequence in ["breadth_first", "depth_first"], \
            f"sequence should be 'breadth_first', given sequence {sequence}"

        self.dim = dim
        self.sequence = sequence

        ids, edge = self._build_binary(dim, sequence)

        super().__init__(edge=edge, dtype=dtype)
        self._dependency = self.dependency_from_edge()

    @staticmethod
    def _build_binary(dim: int, sequence: str = "breadth_first"):
        """
        Build a left-major balanced binary tree with fixed IDs.

        Parameters:
            dim: number of leaves
            sequence: "depth_first" or "breadth_first"

        Returns:
            ids: torch.Tensor [0..n-1]
            deps: torch.Tensor of (parent, child)
        """
        assert dim >= 1
        assert sequence in ["breadth_first", "depth_first"]

        children = {}
        node_counter = 0

        # ---- DFS version (recursive) ----
        def build_dfs(n_leaves):
            nonlocal node_counter
            node = node_counter
            node_counter += 1

            children[node] = []

            if n_leaves > 1:
                left_size = (n_leaves + 1) // 2
                right_size = n_leaves - left_size

                left_child = build_dfs(left_size)
                right_child = build_dfs(right_size)

                children[node] = [left_child, right_child]

            return node

        # ---- BFS version (iterative) ----
        def build_bfs():
            nonlocal node_counter

            queue = deque()
            root = node_counter
            node_counter += 1

            queue.append((root, dim))
            children[root] = []

            while queue:
                node, n_leaves = queue.popleft()

                if n_leaves > 1:
                    left_size = (n_leaves + 1) // 2
                    right_size = n_leaves - left_size

                    left_child = node_counter
                    node_counter += 1
                    right_child = node_counter
                    node_counter += 1

                    children[node] = [left_child, right_child]
                    children[left_child] = []
                    children[right_child] = []

                    queue.append((left_child, left_size))
                    queue.append((right_child, right_size))

            return root

        # ---- Build tree ----
        if sequence == "depth_first":
            root = build_dfs(dim)
        else:
            root = build_bfs()

        n_nodes = node_counter

        # ---- IDs are fixed ----
        ids = torch.arange(n_nodes, dtype=torch.int64)

        # ---- Build dependencies ----
        deps = []
        for parent, childs in children.items():
            for child in childs:
                deps.append([parent, child])

        deps = torch.tensor(deps, dtype=torch.int64)

        return ids, deps

    def dependency_from_edge(self) -> torch.Tensor:

        node_ids = set()
        for parent, child in self.edge.tolist():
            if parent >= 0:
                node_ids.add(int(parent))
            if child >= 0:
                node_ids.add(int(child))

        max_id = max(node_ids)
        table = torch.full((max_id + 1, 3), -1, dtype=torch.int64)
        children_map = {}

        for parent, child in self.edge.tolist():
            if child < 0:
                continue
            parent = int(parent)
            child = int(child)
            table[child, 2] = parent
            children_map.setdefault(parent, []).append(child)

        for parent, children in children_map.items():

            if len(children) > 2:
                raise ValueError(
                    f"Node {parent} has more than 2 children"
                )

            if len(children) >= 1:
                table[parent, 0] = children[0]

            if len(children) == 2:
                table[parent, 1] = children[1]

        return table

    def get_left(self, id: int) -> int:
        return int(self._dependency[int(id)][0])

    def get_right(self, id: int) -> int:
        return int(self._dependency[int(id)][1])

    def get_parent(self, id: int) -> int:
        return int(self._dependency[int(id)][2])
