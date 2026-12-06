import math

import torch
from torch import Tensor

from .optim_btree import Optim_Btree
from ..nuwa import DTYPE, Node


class Optimizer:
    NAME = ["SGD", "Adam", "AdaMax"]

    def __init__(self, btree: Optim_Btree, name: str, dtype=DTYPE) -> None:
        self.btree = btree
        self.name = name
        self.dtype = dtype

    @property
    def btree(self):
        return self._btree

    @btree.setter
    def btree(self, btree: Optim_Btree):
        self._btree = btree

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        assert name in self.NAME, "Optimizer name must be one of: {}".format(self.NAME)
        self._name = name

    @property
    def dtype(self):
        return self._dtype

    @dtype.setter
    def dtype(self, dtype=DTYPE):
        self._dtype = dtype

    def init(self):
        raise NotImplementedError

    def step(self):
        raise NotImplementedError

    def zero_grad(self):
        for node in self.nodes:
            for param in node.parameters():
                param.grad = None


class SGD(Optimizer):
    def __init__(self,
                 btree: Optim_Btree,
                 lr: float,
                 momentum: float = 0.9,
                 decay: bool = False,
                 decay_rate: float = 1,
                 decay_min: float=1e-4):

        super().__init__(btree=btree, name="SGD")
        self._lr_0 = lr
        self.lr = lr
        self.momentum = momentum
        self.decay = decay
        self.decay_rate = decay_rate
        self.decay_min = decay_min

        self.nodes = None
        self.params = None
        self.momentum_buffer = None
        self.grad_buffer = None
        self.iter = None


        self.init()

    @property
    def iter(self):
        return self._iter

    @iter.setter
    def iter(self, iter: int):
        self._iter = iter

    @property
    def lr(self):
        if self.decay:
            lr = self._lr_0 * self.decay_rate / math.sqrt(self.iter)
        else:
            lr = self._lr_0

        if lr < self.decay_min:
            lr = self.decay_min
        self.lr = lr
        return lr

    @lr.setter
    def lr(self, lr: float):
        self._lr = lr

    def init(self):

        self.iter = 0
        self.params = []
        self.grad_buffer = []
        self.momentum_buffer = []

        self.nodes = self.btree.get_non_leaf_node()

        for i, node in enumerate(self.nodes):
            self.momentum_buffer.append({})
            for name, param in node.named_parameters():
                self.momentum_buffer[-1].update({name: torch.zeros_like(param)})

    @torch.no_grad()
    def step(self):
        self.iter += 1
        for i, node in enumerate(self.nodes):
            for name, param in node.named_parameters():
                if param.grad is None:
                    continue
                new_param, self.momentum_buffer[i][name] = self.SGD(param,
                                                                    param.grad,
                                                                    self.lr,
                                                                    self.momentum_buffer[i][name],
                                                                    self.momentum)
                param.copy_(new_param)
        self.zero_grad()

    @staticmethod
    @torch.jit.script
    def SGD(param: torch.Tensor,
            grad: torch.Tensor,
            lr: float,
            momentum_buffer: torch.Tensor,
            momentum: float = 0.9) -> tuple[Tensor, Tensor]:

        assert momentum_buffer.shape == param.shape, "Momentum shape must be the same as param shape"
        momentum_buffer = momentum * momentum_buffer + (1 - momentum) * grad
        param = param - lr * momentum_buffer
        return param, momentum_buffer



class Adam(Optimizer):
    EPSILON = 1e-8

    def __init__(self,
                 btree: Optim_Btree,
                 lr: float,
                 Beta_m: float = 0.9,
                 Beta_v: float = 0.999,
                 decay: float = 0.,
                 decay_rate: float = 1,
                 decay_min: float = 0.,
                 dtype: torch.dtype = DTYPE):

        super().__init__(btree=btree, name="Adam")
        self._lr_0 = lr
        self.lr = lr
        self.Beta_m = Beta_m
        self.Beta_v = Beta_v
        self.decay = decay
        self.decay_rate = decay_rate
        self.decay_min = decay_min
        self.dtype = dtype

        self.nodes = None
        self.params = None
        self.momentum_buffer = None
        self.velocity_buffer = None
        self.grad_buffer = None
        self.iter = None

        self.init()

    @property
    def iter(self):
        return self._iter

    @iter.setter
    def iter(self, iter: int):
        self._iter = iter

    @property
    def lr(self):
        if self.decay:
            lr = self._lr_0 * self.decay_rate / math.sqrt(self.iter)
        else:
            lr = self._lr_0

        if lr < self.decay_min:
            lr = self.decay_min

        self.lr = lr
        return lr

    @lr.setter
    def lr(self, lr: float):
        self._lr = lr

    def init(self):
        self.iter = 0

        self.momentum_buffer = []
        self.velocity_buffer = []

        self.nodes = self.btree.get_non_leaf_node()

        for i, node in enumerate(self.nodes):
            self.momentum_buffer.append({})
            self.velocity_buffer.append({})
            for name, param in node.named_parameters():
                self.momentum_buffer[-1].update({name: torch.zeros_like(param)})
                self.velocity_buffer[-1].update({name: torch.zeros_like(param)})


    @torch.no_grad()
    def step(self):
        self.iter += 1

        for i, node in enumerate(self.nodes):
            for name, param in node.named_parameters():
                if param.grad is None:
                    continue
                new_param, self.momentum_buffer[i][name], self.velocity_buffer[i][name] = self.Adam(param,
                                                                                    param.grad,
                                                                                    self.lr,
                                                                                    self.iter + 1,
                                                                                    self.momentum_buffer[i][name],
                                                                                    self.velocity_buffer[i][name],
                                                                                    self.Beta_m,
                                                                                    self.Beta_v,
                                                                                    self.EPSILON)
                param.copy_(new_param)
        self.zero_grad()

    @staticmethod
    @torch.jit.script
    def Adam(param: torch.Tensor,
             grad: torch.Tensor,
             lr: float,
             iter: int,
             momentum: torch.Tensor,
             velocity: torch.Tensor,
             Beta_m: float = 0.9,
             Beta_v: float = 0.999,
             epsilon: float = EPSILON,
             ):

        assert momentum.shape == param.shape, "Momentum shape must be the same as param shape"
        assert param.shape == velocity.shape, "velocity must have the same shape as param"

        momentum = Beta_m * momentum + (1 - Beta_m) * grad
        velocity = Beta_v * velocity + (1 - Beta_v) * grad ** 2

        momentum_cor = momentum / (1 - Beta_m ** iter)
        velocity_cor = velocity / (1 - Beta_v ** iter)

        param = param - lr * momentum_cor / (torch.sqrt(velocity_cor) + epsilon)

        return param, momentum, velocity


class AdaMax(Optimizer):
    def __init__(self,
                 btree: Optim_Btree,
                 lr: float,
                 Beta_m: float = 0.9,
                 Beta_u: float = 0.999,
                 decay: float = 0.,
                 dtype: torch.dtype = DTYPE):

        super().__init__(btree=btree, name="AdaMax")
        self.lr = lr
        self.Beta_m = Beta_m
        self.Beta_u = Beta_u
        self.decay = decay
        self.dtype = dtype

        self.nodes = None
        self.params = None
        self.momentum_buffer = None
        self.exp_weight_buffer = None
        self.grad_buffer = None
        self.iter = None

        self.init()

    @property
    def iter(self):
        return self._iter

    @iter.setter
    def iter(self, iter: int):
        self._iter = iter

    @property
    def lr(self):
        return self._lr

    @lr.setter
    def lr(self, lr: float):
        self._lr = lr

    def init(self):
        self.iter = 0

        self.params = []
        self.grad_buffer = []
        self.momentum_buffer = []
        self.exp_weight_buffer = []

        self.nodes = self.btree.get_non_leaf_node()

        for i, node in enumerate(self.nodes):
            self.momentum_buffer.append({})
            self.exp_weight_buffer.append({})
            for name, param in node.named_parameters():
                self.momentum_buffer[-1].update({name: torch.zeros_like(param)})
                self.exp_weight_buffer[-1].update({name: torch.zeros_like(param)})

    @torch.no_grad()
    def step(self):

        self.iter += 1

        for i, node in enumerate(self.nodes):
            for name, param in node.named_parameters():
                if param.grad is None:
                    continue
                new_param, self.momentum_buffer[i][name], self.exp_weight_buffer[i][name] = self.AdaMax(param,
                                                                                             param.grad,
                                                                                             self.lr,
                                                                                             self.iter + 1,
                                                                                             self.momentum_buffer[i][name],
                                                                                             self.exp_weight_buffer[i][name],
                                                                                             self.Beta_m,
                                                                                             self.Beta_u)
                param.copy_(new_param)
        self.zero_grad()

        self.lr = self.lr * (1 - self.decay)

    @staticmethod
    @torch.jit.script
    def AdaMax(param: torch.Tensor,
               grad: torch.Tensor,
               lr: float,
               iter: int,
               momentum: torch.Tensor,
               exp_weight: torch.Tensor,
               Beta_m: float = 0.9,
               Beta_u: float = 0.999,
               ):

        assert momentum.shape == param.shape, "Momentum shape must be the same as param shape"
        assert param.shape == exp_weight.shape, "exponentially weight must have the same shape as param"

        momentum = Beta_m * momentum + (1 - Beta_m) * grad
        exp_weight = torch.maximum(Beta_u * exp_weight, torch.abs(grad))

        param = param - (lr / (1 - Beta_m ** iter)) * (momentum / exp_weight)

        return param, momentum, exp_weight
