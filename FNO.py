"""Fourier Neural Operator (FNO) for 2D electromagnetic wave propagation.

Implements the FNO architecture as an alternative backbone to UNet for solving
Maxwell's equations. The FNO operates in spectral (Fourier) space, providing
global receptive fields at every layer — a critical advantage for PDE problems
where wave phenomena create long-range spatial correlations.

Architecture:
    Input -> Lifting (1x1 Conv) -> [Fourier Layers] x N -> Projection (1x1 Conv) -> Output

Each Fourier layer combines:
    1. A spectral convolution (learning in frequency domain) for global interactions
    2. A pointwise convolution (1x1 conv) for local interactions
    3. Instance normalization and GELU activation

Based on: Li et al., "Fourier Neural Operator for Parametric Partial
Differential Equations", ICLR 2021. https://arxiv.org/abs/2010.08895

Requires PyTorch >= 1.7.0 for torch.fft module.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """2D Spectral convolution layer using Fast Fourier Transforms.

    Performs convolution in frequency domain by learning weights for selected
    Fourier modes. This enables O(N log N) computation of global convolutions
    that would be O(N^2) in spatial domain.

    The layer retains only the lowest-frequency modes (controlled by modes1, modes2),
    which is physically motivated: electromagnetic solutions are band-limited
    by the wavelength, so high-frequency Fourier modes carry little physical
    information.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        modes1: Number of Fourier modes to retain in the x-dimension.
        modes2: Number of Fourier modes to retain in the z-dimension.
    """
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        self.scale = 1 / (in_channels * out_channels)
        # Learnable Fourier coefficients stored as real tensors
        # Last dimension = 2 for [real, imaginary] components
        self.weights1 = nn.Parameter(
            self.scale * torch.randn(in_channels, out_channels, self.modes1, self.modes2, 2))
        self.weights2 = nn.Parameter(
            self.scale * torch.randn(in_channels, out_channels, self.modes1, self.modes2, 2))

    def compl_mul2d(self, input, weights):
        """Complex multiplication between input features and Fourier weights.

        Implements (a + bi)(c + di) = (ac - bd) + (ad + bc)i using real-valued
        storage for compatibility with all PyTorch optimizers and mixed precision.

        Args:
            input: (batch, in_channels, x, y, 2) - complex features as real pairs.
            weights: (in_channels, out_channels, x, y, 2) - learned Fourier weights.
        Returns:
            (batch, out_channels, x, y, 2) - complex product.
        """
        # Real part: Re(a)*Re(w) - Im(a)*Im(w)
        real = torch.einsum("bixy,ioxy->boxy", input[..., 0], weights[..., 0]) - \
               torch.einsum("bixy,ioxy->boxy", input[..., 1], weights[..., 1])
        # Imaginary part: Re(a)*Im(w) + Im(a)*Re(w)
        imag = torch.einsum("bixy,ioxy->boxy", input[..., 1], weights[..., 0]) + \
               torch.einsum("bixy,ioxy->boxy", input[..., 0], weights[..., 1])
        return torch.stack([real, imag], dim=-1)

    def forward(self, x):
        """
        Args:
            x: Input tensor, shape (B, in_channels, H, W).
        Returns:
            Output tensor, shape (B, out_channels, H, W).
        """
        batchsize = x.shape[0]
        h, w = x.shape[-2], x.shape[-1]

        # Compute 2D real FFT and view as real tensor pairs
        x_ft = torch.fft.rfft2(x)
        x_ft = torch.view_as_real(x_ft)  # (B, C, H, W//2+1, 2)

        # Initialize output Fourier coefficients
        out_ft = torch.zeros(batchsize, self.out_channels, h, w // 2 + 1, 2,
                             device=x.device, dtype=x.dtype)

        # Multiply relevant Fourier modes:
        # Low-frequency modes (positive frequencies)
        out_ft[:, :, :self.modes1, :self.modes2, :] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2, :], self.weights1)
        # High-frequency modes (negative frequencies, wrapped around)
        out_ft[:, :, -self.modes1:, :self.modes2, :] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2, :], self.weights2)

        # Convert back to complex and apply inverse FFT
        out_ft = torch.view_as_complex(out_ft.contiguous())
        x = torch.fft.irfft2(out_ft, s=(h, w))
        return x


class FourierLayer(nn.Module):
    """Single Fourier layer combining spectral and spatial convolutions.

    The spectral branch captures global (long-range) wave interactions via
    Fourier modes, while the 1x1 convolution captures local material-field
    interactions. Their combination allows the operator to learn both the
    wave propagation physics (global) and material response (local).

    Args:
        width: Number of channels (feature width).
        modes1: Number of Fourier modes in the x-dimension.
        modes2: Number of Fourier modes in the z-dimension.
    """
    def __init__(self, width, modes1, modes2):
        super(FourierLayer, self).__init__()
        self.spectral_conv = SpectralConv2d(width, width, modes1, modes2)
        self.w = nn.Conv2d(width, width, 1)
        self.norm = nn.InstanceNorm2d(width)

    def forward(self, x):
        x1 = self.spectral_conv(x)
        x2 = self.w(x)
        x = self.norm(x1 + x2)
        x = F.gelu(x)
        return x


class FNO2d(nn.Module):
    """2D Fourier Neural Operator for solving Maxwell's equations.

    Drop-in replacement for UNet as the backbone in MaxwellNet. Maintains the
    same input/output interface: (B, in_channels, H, W) -> (B, out_channels, H, W).

    The FNO architecture provides several advantages over convolutional networks
    for PDE solving:
        1. Global receptive field at every layer (via spectral convolutions)
        2. Resolution-invariant learning (the learned operator generalizes across grids)
        3. Efficient O(N log N) computation via FFT

    Args:
        in_channels: Number of input channels (1 for TE mode, 2 for TM mode).
        out_channels: Number of output channels (2 for TE mode, 4 for TM mode).
        modes1: Number of Fourier modes in x-dimension.
        modes2: Number of Fourier modes in z-dimension.
        width: Feature width (number of channels in Fourier layers).
        num_layers: Number of stacked Fourier layers.
    """
    def __init__(self, in_channels=1, out_channels=2, modes1=12, modes2=12,
                 width=32, num_layers=4):
        super(FNO2d, self).__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width

        # Lifting layer: map input channels to higher-dimensional feature space
        self.lifting = nn.Conv2d(in_channels, self.width, 1)

        # Stacked Fourier layers
        self.fourier_layers = nn.ModuleList([
            FourierLayer(self.width, self.modes1, self.modes2)
            for _ in range(num_layers)
        ])

        # Projection layers: map feature width back to output channels
        self.projection = nn.Sequential(
            nn.Conv2d(self.width, self.width * 2, 1),
            nn.GELU(),
            nn.Conv2d(self.width * 2, out_channels, 1)
        )

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, in_channels, H, W).
        Returns:
            Output tensor of shape (B, out_channels, H, W).
        """
        # Lift to higher-dimensional feature space
        x = self.lifting(x)

        # Apply Fourier layers
        for layer in self.fourier_layers:
            x = layer(x)

        # Project back to output channels
        x = self.projection(x)

        return x
