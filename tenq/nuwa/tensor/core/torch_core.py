import torch

""" INTER_FUNCTION """


def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x + y


def subtract(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x - y


def multiply(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x * y


def divide(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x / y


def power(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x ** y


""" BASIC_FUNCTION """


def mean(x: torch.Tensor, axis=None, keepdim=False):
    return x.mean(axis, keepdim=keepdim)


def std(x: torch.Tensor, axis=None, keepdim=False):
    return x.std(axis, keepdim=keepdim)


def var(x: torch.Tensor, axis=None, keepdim=False):
    return x.var(axis, keepdim=keepdim)


def max(x: torch.Tensor, axis=None, keepdim=False):
    return x.max(axis, keepdim=keepdim)


def min(x: torch.Tensor, axis=None, keepdim=False):
    return x.min(axis, keepdim=keepdim)
