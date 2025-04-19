import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedResBlockFreq(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        self.conv = nn.Conv1d(in_channels, out_channels * 2, kernel_size, padding=padding, dilation=dilation)
        self.residual_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None
        self.bn = nn.BatchNorm1d(out_channels * 2)
        
    def forward(self, x):
        """
        x: [B, C, L] where L is the length in frequency bins.
        """
        residual = x if self.residual_conv is None else self.residual_conv(x)
        out = self.bn(self.conv(x))
        # Split into two halves for gating
        out, gate = out.chunk(2, dim=1)
        out = out * torch.sigmoid(gate)
        return F.relu(out + residual)

class FrequencyResNet(nn.Module):
    def __init__(self, num_layers, channels):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(GatedResBlockFreq(channels, channels, kernel_size=3, dilation=2**i))
        self.layers = nn.Sequential(*layers)
        
    def forward(self, x):
        """
        x: [B, C, L] frequency domain representation
        """
        return self.layers(x)

class FrequencyDiffusionModel(nn.Module):
    def __init__(self, input_dim, channels, num_layers):
        super().__init__()
        # For example, use a 1D conv to map from input_dim (real-valued frequency bins) to channels.
        self.input_conv = nn.Conv1d(input_dim, channels, kernel_size=1)
        self.resnet = FrequencyResNet(num_layers, channels)
        # Map back to input dimension
        self.output_conv = nn.Conv1d(channels, input_dim, kernel_size=1)
        
    def forward(self, x):
        """
        x: [B, L] time-domain signal
        """
        # Transform time domain to frequency domain (1D FFT)
        # Note: torch.fft.fft returns complex numbers.
        x_fft = torch.fft.rfft(x, dim=-1)  # [B, L_freq] complex tensor
        # For simplicity, use magnitude (or real part) as input. Alternatively, process real/imag separately.
        x_mag = torch.abs(x_fft)  # [B, L_freq]
        # Add a channel dimension: [B, 1, L_freq]
        x_mag = x_mag.unsqueeze(1)
        
        h = self.input_conv(x_mag)
        h = self.resnet(h)
        out = self.output_conv(h)
        # Optionally, you can invert the transformation to time domain with an inverse FFT.
        # Here we simply return the processed frequency representation.
        return out

# Example usage:
B, L = 8, 1024  # batch size and signal length
x = torch.randn(B, L)
model = FrequencyDiffusionModel(input_dim=1, channels=16, num_layers=4)
out = model(x)
print("Output shape:", out.shape)
