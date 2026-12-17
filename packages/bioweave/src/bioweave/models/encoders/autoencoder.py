import itertools
from collections import OrderedDict

import torch
from torch import nn

from bioweave.utils import step_by_pow_two


class GeometricMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, *, bias: bool = False):
        super().__init__()
        dims = step_by_pow_two(input_dim, output_dim)

        layers = []
        for i, (d_in, d_out) in enumerate(itertools.pairwise(dims)):
            layers.append((f"linear{i}", nn.Linear(d_in, d_out, bias=bias)))

            # nonlinear activation for everything except output
            if i < (len(dims) - 2):
                layers.append((f"relu{i}", nn.ReLU()))

        self.layers = nn.Sequential(OrderedDict(layers))

    def forward(self, x: torch.Tensor):
        return self.layers(x)


class AutoEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 256,
    ):
        super().__init__()
        self.encoder = GeometricMLP(input_dim, latent_dim)
        self.decoder = GeometricMLP(latent_dim, input_dim)

    def forward(self, x: torch.Tensor):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed
