from torch import nn
import torch

from ..util import DTYPE


ACTIVATIONS = {"none": None,
               "ReLU": nn.ReLU,
               "Sigmoid": nn.Sigmoid,
               "Tanh": nn.Tanh,
               "LeakyReLU": nn.LeakyReLU,
               "ELU": nn.ELU,
               "SELU": nn.SELU,
               "GELU": nn.GELU,
               "H": nn.Hardshrink}


class BatchNorm(nn.Module):
    def __init__(self, d, epsilon=1e-5, momentum=0.9, dtype=DTYPE, *args, **kwargs):
        """
        Initialize Batch Normalization.
        :param d: Dimension of the input features.
        :param epsilon: Small constant to avoid division by zero.
        :param momentum: Momentum for running mean and variance.
        """
        super().__init__(*args, **kwargs)
        self.d = d
        self.epsilon = epsilon
        self.momentum = momentum
        self.dtype = dtype

        # Learnable parameters
        self.gamma = nn.Parameter(torch.ones(d, dtype=dtype))  # Scale parameter
        self.beta = nn.Parameter(torch.zeros(d, dtype=dtype))  # Shift parameter

        # Running statistics (used in inference mode)
        self.register_buffer("running_mean", torch.zeros(d, dtype=dtype))
        self.register_buffer("running_var", torch.zeros(d, dtype=dtype))

    def forward(self, x, training=True):
        """
        Forward pass for Batch Normalization.
        :param x: Input array of shape (N, d).
        :param training: Whether the forward pass is in training mode.
        :return: Normalized output of shape (N, d).
        """
        if training:
            # Compute mean and variance across the batch
            self.batch_mean = torch.mean(x, 0)
            self.batch_var = torch.var(x, 0)

            # Normalize
            self.x_normalized = (x - self.batch_mean) / torch.sqrt(self.batch_var + self.epsilon)
            out = self.gamma * self.x_normalized + self.beta

            # Update running statistics
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * self.batch_mean.detach()
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * self.batch_var.detach()
        else:
            # Use running statistics in inference mode
            x_normalized = (x - self.running_mean) / torch.sqrt(self.running_var + self.epsilon)
            out = self.gamma * x_normalized + self.beta

        return out

    def backward(self, dout):
        """
        Backward pass for Batch Normalization.
        :param dout: Upstream gradients of shape (N, d).
        :return: Gradient w.r.t input x of shape (N, d).
        """
        N, d = dout.shape

        # Gradients of scale and shift parameters
        self.dgamma = torch.sum(dout * self.x_normalized, 0)
        self.dbeta = torch.sum(dout, 0)

        # Gradient of the normalized input
        dx_normalized = dout * self.gamma

        # Gradient w.r.t variance
        dvar = torch.sum(dx_normalized * (self.batch_mean - dout) * -0.5 * (self.batch_var + self.epsilon) ** -1.5, 0)

        # Gradient w.r.t mean
        dmean = torch.sum(dx_normalized * -1 / torch.sqrt(self.batch_var + self.epsilon), 0)
        dmean += dvar * torch.sum(-2 * (self.x_normalized), 0) / N

        # Gradient w.r.t input
        dx = dx_normalized / torch.sqrt(self.batch_var + self.epsilon)
        dx += dvar * 2 * (self.batch_mean - dout) / N
        dx += dmean / N

        return dx


class LayerNorm(nn.Module):
    def __init__(self, d, epsilon=1e-5, dtype=DTYPE, *args, **kwargs):

        """
        Initialize Layer Normalization with parameters. (Automatic generated)
        :param d: Dimension of the input features.
        :param epsilon: Small constant to avoid division by zero.
        """
        super().__init__(*args, **kwargs)
        self.d = d
        self.epsilon = epsilon
        self.dtype = dtype
        self.gamma = nn.Parameter(torch.ones(d, dtype=dtype))  # Scale parameter
        self.beta = nn.Parameter(torch.zeros(d, dtype=dtype))  # Shift parameter

    def __call__(self, U_t):
        return self.forward(U_t)

    def forward(self, U_t):
        """
        Forward pass for Layer Normalization.
        :param x: Input array of shape (N, d).
        :return: Normalized output of shape (N, d).
        """
        self.mean = torch.mean(U_t, dim=1, keepdim=True)  # Mean across features
        self.var = torch.var(U_t, dim=1, keepdim=True)    # Variance across features
        self.U_t_norm = (U_t - self.mean) / torch.sqrt(self.var + self.epsilon)  # Normalize
        out = self.gamma * self.U_t_norm + self.beta  # Scale and shift
        return out

    def backward(self, grad_0):
        """
        Backward pass for Layer Normalization.
        :param grad_0: Upstream gradients of shape (N, d).
        :return: Gradient w.r.t input x of shape (N, d).
        """
        N, d = grad_0.shape

        # Gradients of scale and shift parameters
        self.gamma_grad = torch.sum(grad_0 * self.U_t_norm, dim=0)
        self.beta_grad = torch.sum(grad_0, dim=0)

        # Gradient of the normalized input
        grad_0_norm = grad_0 * self.gamma

        # Gradient w.r.t variance
        dvar = torch.sum(grad_0_norm * (self.U_t_norm * -0.5 / torch.sqrt(self.var + self.epsilon)),
                      dim=1, keepdim=True)

        # Gradient w.r.t mean
        dmean = torch.sum(grad_0_norm * -1.0 / torch.sqrt(self.var + self.epsilon), dim=1, keepdim=True)
        dmean += dvar * torch.mean(-2.0 * (self.U_t_norm * torch.sqrt(self.var + self.epsilon)), dim=1, keepdim=True)

        # Gradient w.r.t input
        grad_0_norm = grad_0_norm / torch.sqrt(self.var + self.epsilon)
        grad_0_norm += dvar * 2.0 * self.U_t_norm * torch.sqrt(self.var + self.epsilon) / d
        grad_0_norm += dmean / d

        return grad_0_norm