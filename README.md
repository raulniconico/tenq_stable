## Presentation
This package is a part of project "Apprentissage profond pour l’identification de molécules dans le milieu interstellaire."
at laboratory ISMO. Financed by foundation DATAIA 

`tenq` is the PyTorch version of the HTD / HT-FBR package: all trees are `torch.nn.Module`s, all tensors are 
`torch.Tensor`s, gradients are computed by autograd, and training can run on GPU or be distributed over several GPUs.

See github.com/raulniconico/tensor_stable for cpu only version

<!-- toc -->
- [1. Installation](#1-installation)
  - [1.1 pip](#11-pip)
  - [1.2 Conda](#12-conda)
  - [1.3 GPU cluster (SLURM)](#13-gpu-cluster-slurm)
- [2. Package structure](#2-package-structure)
- [3. HTD & HT-FBR Usage API](#3-htd--ht-fbr-usage-api)
  - [3.1 Tree structure, node id and node rank](#31-tree-structure-node-id-and-node-rank)
  - [3.2 HTD user guide](#32-htd-user-guide)
  - [3.3 HT-FBR user guide](#33-ht-fbr-user-guide)
  - [3.4 Combined (coupled) modes](#34-combined-coupled-modes)
  - [3.5 Inspecting a tree](#35-inspecting-a-tree)
- [4. Optimization of HTD & HT-FBR](#4-optimization-of-htd--ht-fbr)
  - [4.1 Initialization of the database](#41-initialization-of-the-database)
  - [4.2 Initialization of an Optim_Btree](#42-initialization-of-an-optim_btree)
  - [4.3 Optimizer](#43-optimizer)
  - [4.4 Training loop](#44-training-loop)
  - [4.5 Saving](#45-saving)
  - [4.6 Distributed training](#46-distributed-training)
<!-- tocstop -->


## 1. Installation

```bash
git clone -b master https://<TOKEN>@github.com/raulniconico/tenq_stable.git
```

### 1.1 pip
cd to the root of the repository, run:

```bash
pip install -e .
```

The dependencies (PyTorch, numpy, scipy, matplotlib, tqdm, ...) are listed in `requirements.txt`.

### 1.2 Conda
You can create a conda environment, first activate the environment, then install the package at the root:  

```bash
conda create --name tenq python=3.10
conda activate tenq
pip install -e .
conda env export > environment_tenq.yml
```

### 1.3 GPU cluster (SLURM)
`slurm.sh` is a template SLURM job for a GPU node. It loads anaconda and CUDA, activates the conda environment, 
exports `MASTER_ADDR` / `MASTER_PORT` and the NCCL variables needed for distributed training, then launches a python 
script with `srun` (commented alternatives use `torchrun`). Edit the conda environment and the script path, then submit:

```bash
sbatch slurm.sh
```

## 2. Package structure
The tenq package contains four subprojects: 
- **nuwa**: graph computation core: `Node`, `BNode`, `Tree`, `Btree`, `Task`, `NodeTask`, loss functions (`RMSE`, `MSE`), 
  layers (`BatchNorm`, `LayerNorm`), basis functions and interpolators, numerical utilities (SVD, randomized SVD, 
  matricization), CUDA kernels (`util_cuda`), global settings (`set_dtype`, `set_device`, `set_precision`) and 
  `dist.DistManager` for multi-GPU runs.
- **HTD**: `HT_Btree`, the HTD / HT-FBR binary tree with its decomposition and reconstruction API.
- **optim**: optimization of HTD and HT-FBR: `Optim_Btree`, `HTD_Optim_Btree`, `HT_FBR_Optim_Btree`, 
  `Dataset`, `Dataloader`, optimizers (`SGD`, `Adam`, `AdaMax`), propagation kernels (`HTD`, `concatenate`) and 
  `ModelConfig`, `save`, `load`.
- **optim_dist**: `HT_FBR_Optim_Btree_dist`, an HT-FBR tree whose nodes are spread over several workers / GPUs with 
  `torch.distributed.rpc`.

The dependency of the package:

```
tenq/
├── nuwa/        (no dependency)
├── HTD/         (depends on nuwa)
├── optim/       (depends on nuwa, HTD)
├── optim_dist/  (depends on nuwa, optim)
```

The most used classes are also available at the top level: 
`from tenq import HT_Btree, HT_FBR_Optim_Btree, HT_FBR_Optim_Btree_dist`.

The default dtype is `torch.float32`. It can be changed globally with `tenq.set_dtype("float64")` 
(available: "float16", "float32", "float64") or per tree with the `dtype` argument.

## 3. HTD & HT-FBR Usage API
We provide examples for decomposing a tensor with a HTD/HT-FBR binary tree, or training one to fit a tensor.

### 3.1 Tree structure, node id and node rank
Binary trees are built breadth-first. Each node has an integer id, and the modes (dimensions) of the tensor are split 
in half from the root down to the leaves. For a 4D tensor:

```
          0 [0 1 2 3]          level 0
        /            \
   1 [0 1]         2 [2 3]     level 1
   /     \         /     \
3 [0]  4 [1]    5 [2]  6 [3]   level 2
```

You can check the structure of any tree with `draw()`:

```python
from tenq.nuwa import Btree

Btree(4).draw()
```

```
0
├── 1
│   ├── 3
│   └── 4
└── 2
    ├── 5
    └── 6
```

The node rank `k` (and the polynomial degree `deg`) can be given in two ways:

- `int`: the same value is used for every node.
- `dict`: `{node_id: value}`, one entry per node. The root rank should be 1.

```python
k = 10                                                  # every node uses rank 10
k = {0: 1, 1: 10, 2: 10, 3: 8, 4: 8, 5: 8, 6: 8}        # per-node rank for a 4D tree
```

### 3.2 HTD user guide
The class of the HTD binary tree is `HT_Btree`. Its main arguments are:

1. k: dict | int. Node rank
2. A: torch.Tensor. Dense tensor to be decomposed
3. mode: dict | None = None. Custom mode of each node (see [3.4](#34-combined-coupled-modes))
4. poly: str = "none". Basis function used on the leaves ("none" means plain HTD)
5. deg: dict | int = 3. Degree of the basis function on the leaves
6. quad: tuple | list = None. Points for interpolation (HT-FBR only)
7. dim: int | None = None. Number of leaves. Defaults to `A.ndim`, required when `mode` combines modes
8. device = "cpu"
9. dtype: torch.dtype = torch.float32
10. cuda_kernel: bool = False. Use the CUDA kernels of `nuwa.util_cuda`

Call `decomposition()` to decompose the tensor (hierarchical SVD), then `reconstruction()` to reconstruct it:

```python
from tenq.HTD import HT_Btree
from tenq.nuwa import RMSE
import torch

# A is the tensor to be decomposed
A = torch.randn(10, 10, 10, 10)

# node rank
k = {0: 1, 1: 10, 2: 10, 3: 10, 4: 10, 5: 10, 6: 10}

btree_HTD = HT_Btree(k=k, A=A)
btree_HTD.decomposition()
A_HTD_recon = btree_HTD.reconstruction()

print("RMSE:", RMSE.RMSE(A, A_HTD_recon.reshape(A.shape)))
```

`decomposition()` takes optional keyword arguments:
- random_SVD: bool = True. Use randomized SVD
- random_p: int = 10. Oversampling of randomized SVD
- full_SVD: bool = False

Note that the reconstructed tensor is explicitly **vectorized** with shape (N, 1). 
Use reshape() to get a tensor with the same shape as the original tensor.

### 3.3 HT-FBR user guide

The API for HT-FBR is the same, you only need to set `poly`, `deg` and `quad`.
HT-FBR uses polynomials as analytical basis functions on the leaves. The domain of the finite basis is implicitly 
defined by the points for interpolation `quad`. The number of these points is the same as the number of points in each 
dimension of the tensor. 

Available `poly`:
- Polynomials: "cheb" (Chebyshev), "herm" (Hermite), "lagu" (Laguerre)
- Interpolators: "pchip", "cusp" (cubic spline), "akima"
- "none": plain HTD

```python
from tenq.HTD import HT_Btree
import torch

n = 10

# A is a random tensor with n points in each dimension
A = torch.randn(n, n, n, n)

# Points for interpolation. The number of each should be same as A.shape
# "quad" implicitly defines the domain of the finite basis
quad = (torch.linspace(-50, 50, n),
        torch.linspace(-50, 50, n),
        torch.linspace(-50, 50, n),
        torch.linspace(-50, 50, n))

k = {0: 1, 1: 10, 2: 10, 3: 10, 4: 10, 5: 10, 6: 10}  # node rank

btree_HT_FBR = HT_Btree(k=k, A=A, poly="herm", deg=8, quad=quad)
btree_HT_FBR.decomposition()
A_HT_FBR_recon = btree_HT_FBR.reconstruction(quad=quad)
```

### 3.4 Combined (coupled) modes
By default every leaf holds one mode. With `mode` you can give a custom split of the modes, so that a leaf holds 
several strongly coupled modes. `mode` is a dict `{node_id: list_of_modes}`. In this case pass `dim`, the number of 
leaves of the tree.

```python
from tenq.HTD import HT_Btree
import torch

A = torch.randn(10, 10, 10, 10, 10, 10)

#               0 [0 1 2 3 4 5]
#             /                 \
#        1 [0 1 2]          2 [3 4 5]
#        /      \           /      \
#   3 [0 1]   4 [2]    5 [3 4]    6 [5]
mode = {0: [0, 1, 2, 3, 4, 5], 1: [0, 1, 2], 2: [3, 4, 5], 3: [0, 1], 4: [2], 5: [3, 4], 6: [5]}
k = {0: 1, 1: 20, 2: 20, 3: 10, 4: 5, 5: 10, 6: 5}
deg = {3: 7, 4: 7, 5: 7, 6: 7}   # degree on each leaf

btree = HT_Btree(dim=4, k=k, mode=mode, A=A, deg=deg, poly="pchip")
btree.decomposition()
A_recon = btree.reconstruction()
```

### 3.5 Inspecting a tree

```python
btree.draw()                            # print the tree structure
btree.draw_leaf(id=3, cols=5)           # plot the factors of leaf 3
btree.print_total_rank()                # node rank used by each node
btree.print_total_params()              # number of parameters of each node
btree.get_total_rank()                  # sum of node ranks
btree.get_total_params_number()         # number of parameters (B_t of non-leaf nodes, factors of leaves)
btree.get_singular_value_list()         # singular values of each level
btree.get_singular_value_proportion()   # cumulative proportion of the singular values of each level
```


## 4. Optimization of HTD & HT-FBR
Hereafter is the optimization of HTD and HT-FBR trees, where all the factors and weights are learned. 
The optim package uses a batched strategy for training: the input and label are split into batches of size B. 
For training the binary tree, one needs `tenq.optim.Optim_Btree`. To be more precise, 
`tenq.optim.HTD_Optim_Btree` and `tenq.optim.HT_FBR_Optim_Btree`.

The optimization follows these steps:
1. Initialization of the database
2. Initialization of an Optim Binary tree (Optim_Btree)
3. Initialization of an optimizer
4. Forward propagate the batched training data into the Optim Btree
5. Evaluate the quality of the prediction (loss function)
6. Backward propagate the gradient of the loss (autograd)
7. Optimizer updates the weights (transfer tensors)
8. If the loss converges, exit. Else, return to 4.

### 4.1 Initialization of the database
The database is suggested to use `tenq.optim.Dataset` and `tenq.optim.Dataloader`. 

- **HT-FBR**: the input coordinates should have a shape of (N, D) where N is the total number of samplings and D is the 
  dimension of the input coordinates.
- **HTD**: the input is the index of the entries in the vectorized tensor, with shape (N, 1).

The label should be (N, 1) to align with the input. Note that shape (N, 1) is not the same as (N, ). 
Make sure the second dimension is 1.

The Dataloader splits the training data into batches. In each batch it returns an input with shape 
(B, D) and a label with shape (B, 1). Call `Dataloader.init()` to reshuffle the batches (e.g. at each epoch). 
A sampler (for example `torch.utils.data.DistributedSampler`) can be given with `sampler=`.

```python
from tenq.optim import Dataset, Dataloader
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

# a training input with 10,000 samplings and 4 dimensions
train_coor = torch.randn(10000, 4, device=device)
# training energy has a shape (10000, 1)
train_energy = torch.randn(10000, 1, device=device)

# set batch size
batch_size = 1000

# Initialize Dataset and Dataloader
train_set = Dataset(train_coor, train_energy)
train_loader = Dataloader(train_set, batch_size=batch_size, shuffle=True)
```

### 4.2 Initialization of an Optim_Btree
All the settings are given to the constructor; the tree is fully initialized when it is created 
(no separate `init()` call is needed). `k` and `shape` decide the actual shape of the factors and of the weights.

`HT_FBR_Optim_Btree` arguments:

1. k: dict | int. Node rank
2. shape: tuple. The size of the factor of each dimension
3. kernel: str = "concatenate". Kernel for propagation ("concatenate" or "HTD")
4. mode: dict | None = None. Custom mode of each node (see [3.4](#34-combined-coupled-modes))
5. initialisation: str = "none". One of "none", "xavier_normal", "xavier_uniform", "rankwise"
6. init_rate: float = 1.0. Scaling of the initial weights
7. activation: str = None. Activation function
8. BN: bool = False. Batch normalization
9. LN: bool = False. Layer normalization
10. DO_rate: float = 0. Dropout rate
11. poly: str = "none". The polynomial to be used
12. deg: dict | int = None. Degree of polynomial
13. quad: tuple = None. Mesh for interpolation, one tensor per dimension
14. device: str = "cpu"
15. dtype: torch.dtype = torch.float32
16. cuda_kernel: bool = False. Use the CUDA kernels of `nuwa.util_cuda`

```python
from tenq.optim import HT_FBR_Optim_Btree
import torch

# node rank
k = 10
# The expected size of the factor of each dimension
shape = (10, 10, 10, 10)
# Polynomial anchor mesh
quad = tuple(torch.linspace(-3, 3, 10) for _ in range(4))

btree = HT_FBR_Optim_Btree(k=k,
                           shape=shape,
                           kernel="concatenate",
                           poly="herm",             # Hermite polynomial as FBR
                           deg=7,                   # degree 7
                           quad=quad,
                           initialisation="xavier_normal")
btree.to(device)
```

`HTD_Optim_Btree` takes the same arguments except `poly`, `deg` and `quad`. Its default kernel is "HTD" and its default 
initialisation is "xavier_normal". Its input is the index of the entries of the vectorized tensor:

```python
from tenq.optim import HTD_Optim_Btree

btree_HTD = HTD_Optim_Btree(k=10, shape=(10, 10, 10, 10), kernel="HTD")
```

### 4.3 Optimizer
Optimizers are in `tenq.optim`: `SGD`, `Adam` and `AdaMax`. They take the tree as the first argument. 
`step()` updates the weights and then clears their gradients.

```python
from tenq.optim import Adam, SGD, AdaMax

optimizer = Adam(btree, lr=1e-2)
# optimizer = SGD(btree, lr=1e-2, momentum=0.9)
# optimizer = AdaMax(btree, lr=2e-3)
```

The learning rate can be changed during the training with `optimizer.lr = ...`.

Since an `Optim_Btree` is a `torch.nn.Module`, any PyTorch optimizer and scheduler can be used as well:

```python
from torch.optim.lr_scheduler import StepLR

optimizer = torch.optim.Adam(btree.parameters(), lr=1e-2)
scheduler = StepLR(optimizer, step_size=500, gamma=0.5)
```

### 4.4 Training loop
During the training loop:

**Prediction:** `predict = btree(feature)` (same as `btree.forward(feature)`)

**Loss function:** `loss = loss_function(predict, label)`

**Backpropagation:** `loss.backward()`

**Optimization:** `optimizer.step()` (call `optimizer.zero_grad()` first when using a `torch.optim` optimizer)

```python
from tenq.nuwa import RMSE
from tqdm import tqdm

loss_function = RMSE()

NUM_EPOCHS = 1000
train_losses = []
tepoch = tqdm(range(1, NUM_EPOCHS + 1), unit="epoch")

# training
for epoch in tepoch:

    tepoch.set_description(f"Epoch {epoch}")
    # In each epoch, shuffle the training set
    train_loader.init()
    loss = 0

    for feature, label in train_loader:
        # 1. Forward propagation. Input of the HT-FBR tree is coordinates
        predict = btree(feature)
        # 2. Compute RMSE loss
        batch_loss = loss_function(predict, label)
        loss += batch_loss.item()
        # 3. Backward propagate the gradient of the loss function (autograd)
        batch_loss.backward()
        # 4. Optimize the weights
        optimizer.step()

    train_losses.append(loss / len(train_loader))
    tepoch.set_postfix(loss=loss / len(train_loader))
```

For inference, `btree.predict(feature)` runs the forward pass without gradient and without dropout. 
`HT_FBR_Optim_Btree.grad(feature)` gives the gradient of the prediction with respect to the coordinates 
(finite differences, for one point inside the domain of `quad`).

### 4.5 Saving
Trees provide `save()` and `load()` based on pickle:

```python
btree.save("my_tree")                              # writes my_tree.btree
btree = HT_FBR_Optim_Btree.load("my_tree.btree")
```

A loaded `Optim_Btree` can be used for prediction or to resume the training directly (create a new optimizer for it).

Hyperparameters and training history can be stored with `tenq.optim.ModelConfig`, `tenq.optim.save` and 
`tenq.optim.load`:

```python
from tenq import optim
from tenq.optim import ModelConfig

config = ModelConfig(name="my_training", model=btree.name, k=10, shape=shape, kernel="concatenate",
                     poly="herm", deg=7, lr=1e-2, batch_size=batch_size)

optim.save("checkpoint.pt", {"train_losses": train_losses, "config": config(), "tree": btree})
checkpoint = optim.load("checkpoint.pt")
```

`config()` returns the hyperparameters as a dict.

### 4.6 Distributed training
`tenq.optim_dist.HT_FBR_Optim_Btree_dist` places the nodes of an HT-FBR tree on several workers (one process per 
GPU) with `torch.distributed.rpc`. It takes the same arguments as `HT_FBR_Optim_Btree`, plus:

- workers: list[str]. RPC worker names; node `i` is placed on `workers[i % len(workers)]`
- devices: list. GPU of each worker

`tenq.nuwa.dist.DistManager` reads the rank and world size from `torchrun` or `srun` (see `slurm.sh`), sets the GPU of 
the process and initializes the NCCL process group and RPC. The remote nodes are created when `init()` is called, 
after RPC is up:

```python
from torch.distributed import rpc
from tenq.nuwa.dist import DistManager
from tenq.optim_dist import HT_FBR_Optim_Btree_dist

manager = DistManager()
manager.rpc_init()

if manager.get_rank() == 0:
    btree = HT_FBR_Optim_Btree_dist(k=k, shape=shape, kernel="concatenate", poly="herm", deg=7, quad=quad,
                                    initialisation="xavier_normal",
                                    workers=manager.get_workers(), devices=manager.get_devices())
    btree.init()
    predict = btree(feature)

manager.rpc_shutdown()
```

Full example is in `example/optim_HONO.ipynb` (HT-FBR training of a 6D HONO PES on GPU).
