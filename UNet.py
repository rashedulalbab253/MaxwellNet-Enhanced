

import torch
from torch import nn
import torch.nn.functional as F


def get_activation(name='celu'):
    """Return a new activation module instance by name.

    Supported activations: 'celu' (default), 'silu', 'gelu', 'relu'.
    SiLU and GELU require PyTorch >= 1.7.0.
    """
    activations = {
        'celu': nn.CELU,
        'silu': nn.SiLU,
        'gelu': nn.GELU,
        'relu': nn.ReLU,
    }
    name_lower = name.lower()
    if name_lower not in activations:
        raise ValueError("Unsupported activation '{}'. Choose from: {}".format(
            name, list(activations.keys())))
    return activations[name_lower]()


class AttentionGate(nn.Module):
    """Attention gate for skip connections in UNet decoder.

    Gates encoder features using decoder context, allowing the network
    to focus on spatially relevant regions for scattering computation.

    Based on: Oktay et al., "Attention U-Net: Learning Where to Look
    for the Pancreas", MIDL 2018.

    Args:
        gate_channels: Number of channels in the gating signal (from decoder).
        skip_channels: Number of channels in the skip connection (from encoder).
        inter_channels: Number of intermediate channels for attention computation.
    """
    def __init__(self, gate_channels, skip_channels, inter_channels):
        super(AttentionGate, self).__init__()
        self.W_gate = nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=True)
        self.W_skip = nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=True)
        self.psi = nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, gate, skip):
        """
        Args:
            gate: Decoder features (gating signal), shape (B, gate_channels, H, W).
            skip: Encoder features (skip connection), shape (B, skip_channels, H, W).
        Returns:
            Attention-weighted skip features, shape (B, skip_channels, H, W).
        """
        g = self.W_gate(gate)
        s = self.W_skip(skip)
        # Handle spatial dimension mismatch after upsampling
        if g.shape[2:] != s.shape[2:]:
            g = F.interpolate(g, size=s.shape[2:], mode='bilinear', align_corners=True)
        attention = self.relu(g + s)
        attention = self.psi(attention)
        attention = self.sigmoid(attention)
        return skip * attention


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=2, depth=5, wf=6, norm='weight', up_mode='upconv',
                 residual=False, activation='celu', attention=False):
        """Enhanced UNet with optional residual connections, configurable activations, and attention gates.

        New parameters default to original behavior for full backward compatibility.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            depth: Depth of the UNet (number of encoder/decoder levels).
            wf: Initial filter count (width factor). Channel count doubles each level.
            norm: Normalization type ('weight', 'batch', or 'no').
            up_mode: Upsampling mode ('upconv' for transposed conv, 'upsample' for bilinear).
            residual: If True, add residual (skip) connections within each conv block.
            activation: Activation function name ('celu', 'silu', 'gelu', 'relu').
            attention: If True, add attention gates to skip connections in the decoder.
        """
        super(UNet, self).__init__()
        assert up_mode in ('upconv', 'upsample')
        self.down_path = nn.ModuleList()
        self.up_path = nn.ModuleList()

        prev_channels = int(in_channels)

        for i in range(depth):
            if i != depth - 1:
                if i == 0:
                    self.down_path.append(UNetConvBlock(
                        prev_channels, [wf * (2 ** i), wf * (2 ** i)], 3, 0, norm,
                        residual=residual, activation=activation))
                else:
                    self.down_path.append(UNetConvBlock(
                        prev_channels, [wf * (2 ** i), wf * (2 ** i)], 3, 0, norm,
                        residual=residual, activation=activation))
                prev_channels = int(wf * (2 ** i))
                self.down_path.append(nn.AvgPool2d(2))
            else:
                self.down_path.append(UNetConvBlock(
                    prev_channels, [wf * (2 ** i), wf * (2 ** (i - 1))], 3, 0, norm,
                    residual=residual, activation=activation))
                prev_channels = int(wf * (2 ** (i - 1)))

        for i in reversed(range(depth - 1)):
            self.up_path.append(
                UNetUpBlock(prev_channels, [wf * (2 ** i), int(wf * (2 ** (i - 1)))], up_mode, 3, 0, norm,
                            residual=residual, activation=activation, attention=attention))
            prev_channels = int(wf * (2 ** (i - 1)))

        self.last_conv = nn.Conv2d(
            prev_channels, out_channels, kernel_size=1, padding=0, bias=False)

    def forward(self, scat_pot):
        blocks = []
        x = scat_pot
        for i, down in enumerate(self.down_path):
            x = down(x)
            if i % 2 == 0 and i != (len(self.down_path) - 1):
                blocks.append(x)
        for i, up in enumerate(self.up_path):
            x = up(x, blocks[-i - 1])

        return self.last_conv(x)


class UNetConvBlock(nn.Module):
    def __init__(self, in_size, out_size, kersize, padding, norm,
                 residual=False, activation='celu'):
        """Convolutional block with optional residual connection.

        When residual=True, adds a learnable skip connection from input to output.
        A 1x1 projection is used when input and output channel counts differ.

        Args:
            in_size: Input channels.
            out_size: List of [intermediate_channels, output_channels].
            kersize: Convolution kernel size.
            padding: Padding size.
            norm: Normalization type.
            residual: If True, add a skip connection from input to output.
            activation: Activation function name.
        """
        super(UNetConvBlock, self).__init__()
        self.residual = residual

        block = []
        if norm == 'weight':
            block.append(nn.ReplicationPad2d(1))
            block.append(nn.utils.weight_norm((nn.Conv2d(in_size, out_size[0], kernel_size=int(kersize),
                                                         padding=int(0), bias=True)), name='weight'))
            block.append(get_activation(activation))
            block.append(nn.ReplicationPad2d(1))
            block.append(nn.utils.weight_norm((nn.Conv2d(out_size[0], out_size[1], kernel_size=int(kersize),
                                                         padding=int(0), bias=True)), name='weight'))
        elif norm == 'batch':
            block.append(nn.ReflectionPad2d(1))
            block.append(nn.Conv2d(in_size, out_size[0], kernel_size=int(kersize),
                                   padding=int(padding), bias=True))
            block.append(nn.BatchNorm2d(out_size[0]))
            block.append(get_activation(activation))

            block.append(nn.ReflectionPad2d(1))
            block.append(nn.Conv2d(out_size[0], out_size[1], kernel_size=int(kersize),
                                   padding=int(padding), bias=True))
            block.append(nn.BatchNorm2d(out_size[1]))

        elif norm == 'no':
            block.append(nn.ReplicationPad2d(1))
            block.append((nn.Conv2d(in_size, out_size[0], kernel_size=int(kersize),
                                    padding=int(0), bias=True)))
            block.append(get_activation(activation))
            block.append(nn.ReplicationPad2d(1))
            block.append((nn.Conv2d(out_size[0], out_size[1], kernel_size=int(kersize),
                                    padding=int(0), bias=True)))

        self.block = nn.Sequential(*block)

        # Residual (skip) connection with 1x1 projection if channel dimensions differ
        if self.residual:
            if in_size != out_size[1]:
                self.residual_proj = nn.Conv2d(in_size, out_size[1], kernel_size=1, bias=False)
            else:
                self.residual_proj = nn.Identity()

    def forward(self, x):
        out = self.block(x)
        if self.residual:
            out = out + self.residual_proj(x)
        return out


class UNetUpBlock(nn.Module):
    def __init__(self, in_size, out_size, up_mode, kersize, padding, norm,
                 residual=False, activation='celu', attention=False):
        """Upsampling block with optional attention gates on skip connections.

        When attention=True, encoder features are gated by decoder context before
        concatenation, allowing the network to suppress irrelevant spatial regions.

        Args:
            in_size: Input channels from decoder.
            out_size: List of [intermediate_channels, output_channels].
            up_mode: Upsampling mode.
            kersize: Convolution kernel size.
            padding: Padding size.
            norm: Normalization type.
            residual: If True, use residual connections in the conv block.
            activation: Activation function name.
            attention: If True, use attention gates on skip connections.
        """
        super(UNetUpBlock, self).__init__()
        block = []
        if up_mode == 'upconv':
            block.append(nn.ConvTranspose2d(in_size, in_size,
                         kernel_size=2, stride=2, bias=False))
        elif up_mode == 'upsample':
            block.append(nn.Upsample(mode='bilinear', scale_factor=2))
            block.append(nn.Conv2d(in_size, in_size,
                         kernel_size=1, bias=False))

        self.block = nn.Sequential(*block)
        self.conv_block = UNetConvBlock(
            in_size * 2, out_size, kersize, padding, norm,
            residual=residual, activation=activation)

        # Attention gate for skip connection
        self.use_attention = attention
        if self.use_attention:
            inter_channels = max(in_size // 2, 1)
            self.attention_gate = AttentionGate(
                gate_channels=in_size,
                skip_channels=in_size,
                inter_channels=inter_channels
            )

    def forward(self, x, bridge):
        up = self.block(x)
        if self.use_attention:
            bridge = self.attention_gate(up, bridge)
        out = torch.cat([up, bridge], 1)
        out = self.conv_block(out)
        return out
