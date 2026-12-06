import pickle

import torch


@torch.jit.script
def kron_concatenate(U_l: torch.Tensor, U_r: torch.Tensor) -> torch.Tensor:
    """
    Computes the Kronecker-like product row-wise between U_l and U_r.

    :param U_l: Left input tensor (shape: U_l_x, U_l_y)
    :param U_r: Right input tensor (shape: U_r_x, U_r_y)
    :param prod: Output tensor (preallocated, shape: U_l_x, U_l_y * U_r_y)
    :return: Updated prod tensor
    """
    U_l_x, U_l_y = U_l.shape
    U_r_x, U_r_y = U_r.shape

    # Ensure U_l and U_r have the same first dimension
    assert U_l_x == U_r_x, "left and right factor should have the same shape[0]"

    # Vectorized computation for efficiency
    i = torch.arange(U_l_y * U_r_y, device=U_l.device)
    prod = (U_l[:, i // U_r_y] * U_r[:, i % U_r_y])

    return prod


def t_m_m_with_kron_prod_HTD(index: torch.Tensor,
                             B: torch.Tensor,
                             U_l: torch.Tensor,
                             U_r: torch.Tensor,
                             values: torch.Tensor,
                             kron_prod: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """

    The single entry method compute only one point in the initial tensor A

    The performance is not optimal since every outer product need to be calculated
    for each point occurs in A.

    !!! B is matricised

    :param B:
    :param U_l:
    :param U_r:
    :return:
    """
    assert index.numel() == values.numel(), "the size of index of values is different than the size of values"

    U_t_x, U_t_y = values.shape
    kron_prod_x, kron_prod_y = kron_prod.shape
    U_l_x, U_l_y = U_l.shape
    U_r_x, U_r_y = U_r.shape

    position = torch.arange(index.numel(), device=index.device)

    a = (index % (U_l_x * U_r_x)) // U_r_x
    x = (index % (U_l_x * U_r_x)) % U_r_x

    kron = (U_l[a].unsqueeze(2) * U_r[x].unsqueeze(1)).reshape(index.numel(), U_l_y * U_r_y)
    kron_prod = torch.cat([kron[:kron_prod_x], kron_prod[kron.shape[0]:]])

    values = values.index_put((position % U_t_x, position // U_t_x),
                              (kron * B[:, index // (U_l_x * U_r_x)].T).sum(dim=1),
                              accumulate=True)
    return values, kron_prod


class ModelConfig:
    def __init__(self,
                 name: str = None,
                 model: str = None,
                 k: tuple = None,
                 shape: tuple = None,
                 activation: str = None,
                 BN: bool = None,
                 LN: bool = None,
                 DO_rate: float = None,
                 init_factor: float = None,
                 kernel: str = None,
                 deg: int = None,
                 poly: str = None,
                 coor: tuple = None,
                 lr: float = None,
                 decay: float = None,
                 sample_size: int = None,
                 batch_size: int = None
                 ):
        self.name = name
        self.model = model
        self.k = k
        self.shape = shape
        self.activation = activation
        self.BN = BN
        self.LN = LN
        self.DO_rate = DO_rate
        self.init_factor = init_factor
        self.kernel = kernel
        self.deg = deg
        self.poly = poly
        self.coor = coor
        self.lr = lr
        self.decay = decay
        self.sample_size = sample_size
        self.batch_size = batch_size

    def __call__(self, *args, **kwargs):
        return {"name": self.name,
                "model": self.model,
                "k": self.k,
                "shape": self.shape,
                "activation": self.activation,
                "BN": self.BN,
                "LN": self.LN,
                "DO_rate": self.DO_rate,
                "init_factor": self.init_factor,
                "kernel": self.kernel,
                "deg": self.deg,
                "poly": self.poly,
                "coor": self.coor,
                "lr": self.lr,
                "decay": self.decay,
                "sample_size": self.sample_size,
                "batch_size": self.batch_size
                }

def save(filename, dict):
    with open(filename, 'wb') as file:
        pickle.dump(dict, file, protocol=pickle.HIGHEST_PROTOCOL)

def load(filename):
    with open(filename, 'rb') as file:
        dict = pickle.load(file)
        return dict