# -*-Encoding: utf-8 -*-
# ---------------------------------------------------------------
# Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for NVAE. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import average_tensor
from collections import OrderedDict
from torch.nn import SiLU
from torch.nn.utils import weight_norm

swish = SiLU()
BN_EPS = 1e-5
SYNC_BN = False

OPS = OrderedDict([
    ('res_elu', lambda Cin, Cout, stride: ELUConv(Cin, Cout, 3, stride, 1)),
    ('res_bnelu', lambda Cin, Cout, stride: BNELUConv(Cin, Cout, 3, stride, 1)),
    ('res_bnswish', lambda Cin, Cout, stride: BNSwishConv(Cin, Cout, 3, stride, 1)),
    ('res_bnswish5', lambda Cin, Cout, stride: BNSwishConv(Cin, Cout, 3, stride, 2, 2)),
    ('mconv_e6k5g0', lambda Cin, Cout, stride: InvertedResidual(Cin, Cout, stride, ex=6, dil=1, k=5, g=1)),
    ('mconv_e3k5g0', lambda Cin, Cout, stride: InvertedResidual(Cin, Cout, stride, ex=3, dil=1, k=5, g=1)),
    ('mconv_e3k5g8', lambda Cin, Cout, stride: InvertedResidual(Cin, Cout, stride, ex=3, dil=1, k=5, g=8)),
    ('mconv_e6k11g0', lambda Cin, Cout, stride: InvertedResidual(Cin, Cout, stride, ex=6, dil=1, k=11, g=0)),
])


class SyncBatchNormSwish(nn.BatchNorm2d):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
                 track_running_stats=True, process_group=None):
        super(SyncBatchNormSwish, self).__init__(num_features, eps, momentum, affine, track_running_stats)
        self.process_group = process_group
        self.ddp_gpu_size = None
        self.momentum = momentum
        self.epsilon = eps

    def forward(self, x):
        # use the public buffers running_mean / running_var
        out = F.batch_norm(
            x,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            self.training or not self.track_running_stats,
            self.momentum,
            self.eps
        )
        # Swish activation: x * sigmoid(x)
        return out * torch.sigmoid(out)



def get_skip_connection(C, stride, channel_mult):
    if stride == 1:
        return Identity()
    elif stride == 2:
        return FactorizedReduce(C, int(channel_mult * C))
    elif stride == -1:
        return nn.Sequential(UpSample(), 
                             weight_norm(nn.Conv2d(C,int(C / channel_mult),
                                                   kernel_size=1,), name="weight", dim=0))




def norm(t, dim):
    return torch.sqrt(torch.sum(t * t, dim))


def logit(t):
    return torch.log(t) - torch.log(1 - t)


def act(t):
    # The following implementation has lower memory.
    return swish(t)#SwishFN.apply(t)


# class SwishFN(torch.nn.Module):
#     def forward(ctx, i):
#         result = i * F.sigmoid(i)
#         ctx.save_for_backward(i)
#         return result

#     def backward(ctx, grad_output):
#         i = ctx.saved_tensor()[0]
#         sigmoid_i = F.sigmoid(i)
#         return grad_output * (sigmoid_i * (1 + i * (1 - sigmoid_i)))


class Swish(nn.Module):
    def __init__(self):
        super(Swish, self).__init__()

    def forward(self, x):
        return act(x)


def normalize_weight_jit(log_weight_norm, weight):
    n = torch.exp(log_weight_norm)
    wn = torch.sqrt(torch.sum(weight * weight, [1, 2, 3]))   # norm(w)
    weight = n * weight / (wn.reshape((-1, 1, 1, 1)) + 1e-5)
    return weight


class Conv2D(nn.Module):
    """
    A PyTorch port of your Paddle Conv2D with built-in weight normalization.
    Drops the custom ``log_weight_norm`` buffer in favor of nn.utils.weight_norm.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
        data_init: bool = False,      # retained signature, no-op by default
        use_weight_norm: bool = True,
    ):
        super().__init__()
        self.data_init = data_init

        # build the base conv
        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        # wrap with PyTorch's weight_norm if requested
        if use_weight_norm:
            self.conv = weight_norm(conv, name="weight", dim=0)
        else:
            self.conv = conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # if you had any data-based init logic, you could hook it here
        return self.conv(x)

# class Conv2D(nn.Conv2d):
#     """Allows for weights as input."""

#     def __init__(self, C_in, C_out, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False, data_init=False,
#                  weight_norm=True):
#         """
#         Args:
#             use_shared (bool): Use weights for this layer or not?
#         """
#         super(Conv2D, self).__init__(C_in, C_out, kernel_size, stride, padding, dilation, groups)


#         self.data_init = data_init
#         self.init_done = False
#         self.stride = stride
#         self.padding = padding
#         self.dilation = dilation
#         self.groups = groups
#         self.weight_normalized = weight_norm

#     def forward(self, x):

#         # do data based initialization
#         #print(f"Conv2D got x.device={x.device}, weight.device={self.weight_normalized.device}")
#         # print(self.weight_normalized.shape)
#         bias = self.bias
#         base_conv = nn.Conv2d(x, self.weight_normalized, bias, self.stride,
#                         self.padding, self.dilation, self.groups)

#         return weight_norm(base_conv, name="weight", dim=0)

#     def normalize_weight(self):
#         """ applies weight normalization """
#         if self.log_weight_norm is not None:
#             weight = normalize_weight_jit(self.log_weight_norm, self.weight)
#         else:
#             weight = self.weight

#         return weight


class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


class SyncBatchNorm(nn.Module):
    def __init__(self, *args, **kwargs):
        super(SyncBatchNorm, self).__init__()
        self.bn = nn.BatchNorm1d(*args, **kwargs)

    def forward(self, x):
        return self.bn(x)


# quick switch between multi-gpu, single-gpu batch norm
def get_batchnorm(num_features, epsilon=BN_EPS, momentum=0.05):
    return nn.BatchNorm2d(num_features, eps=epsilon, momentum=momentum)


class ELUConv(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, stride=1, padding=0, dilation=1):
        super(ELUConv, self).__init__()
        self.upsample = stride == -1
        stride = abs(stride)
        # here’s the weight-normalized conv
        base_conv = nn.Conv2d(
            C_in,
            C_out,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        )
        # apply weight-norm along the output-channel dim
        self.conv_0 = weight_norm(base_conv, name="weight", dim=0)

    def forward(self, x):
        out = F.elu(x)
        if self.upsample:
            out = F.interpolate(out, scale_factor=2, mode='nearest')
        out = self.conv_0(out)
        return out


class BNELUConv(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, stride=1, padding=0, dilation=1):
        super(BNELUConv, self).__init__()
        self.upsample = stride == -1
        stride = abs(stride)
        self.bn = get_batchnorm(C_in, epsilon=BN_EPS, momentum=0.05)
        base_conv = nn.Conv2d(C_in, C_out, kernel_size, stride=stride, padding=padding, bias=True, dilation=dilation)
        self.conv_0 = weight_norm(base_conv, name="weight", dim=0)

    def forward(self, x):
        x = self.bn(x)
        out = F.elu(x)
        if self.upsample:
            out = F.interpolate(out, scale_factor=2, mode='nearest')
        out = self.conv_0(out)
        return out


class BNSwishConv(nn.Module):
    """ReLU + Conv2d + BN."""

    def __init__(self, C_in, C_out, kernel_size, stride=1, padding=0, dilation=1):
        super(BNSwishConv, self).__init__()
        self.upsample = stride == -1
        stride = abs(stride)
        bn = nn.SyncBatchNorm(num_features=C_in, eps=BN_EPS, momentum=0.05)
        act = nn.SiLU()   # same as x * sigmoid(x)
        self.bn_act = nn.Sequential(bn, act)

        #self.conv_0 = Conv2D(C_in, C_out, kernel_size, stride=stride, padding=padding, bias=True, dilation=dilation)
        base_conv = nn.Conv2d(C_in, C_out,kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation,bias=True,)
        # apply weight-norm along the output-channel dim
        self.conv_0 = weight_norm(base_conv, name="weight", dim=0)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): of size (B, C_in, H, W)
        """
        out = self.bn_act(x)
        if self.upsample:
            out = F.interpolate(out, scale_factor=2, mode='nearest')
        out = self.conv_0(out)
        return out


class FactorizedReduce(nn.Module):
    def __init__(self, C_in, C_out):
        super().__init__()
        assert C_out % 2 == 0
        c1 = C_out // 4
        c2 = C_out // 4
        c3 = C_out // 4
        c4 = C_out - 3 * (C_out // 4)

        self.conv_1 = weight_norm(nn.Conv2d(C_in, c1, 1, stride=2, padding=0, bias=True), name='weight', dim=0)
        self.conv_2 = weight_norm(nn.Conv2d(C_in, c2, 1, stride=2, padding=0, bias=True), name='weight', dim=0)
        self.conv_3 = weight_norm(nn.Conv2d(C_in, c3, 1, stride=2, padding=0, bias=True), name='weight', dim=0)
        self.conv_4 = weight_norm(nn.Conv2d(C_in, c4, 1, stride=2, padding=0, bias=True), name='weight', dim=0)

    def forward(self, x):
        y1 = self.conv_1(x[:, :,  :, :])
        y2 = self.conv_2(x[:, :, 1:, :])
        y3 = self.conv_3(x[:, :,  :, :])
        y4 = self.conv_4(x[:, :, 1:, :])
        return torch.cat([y1, y2, y3, y4], dim=1)

# class FactorizedReduce(nn.Module):
#     def __init__(self, C_in, C_out):
#         super(FactorizedReduce, self).__init__()
#         assert C_out % 2 == 0
#         self.conv_1 = Conv2D(C_in, C_out // 4, 1, stride=2, padding=0, bias=True)
#         self.conv_2 = Conv2D(C_in, C_out // 4, 1, stride=2, padding=0, bias=True)
#         self.conv_3 = Conv2D(C_in, C_out // 4, 1, stride=2, padding=0, bias=True)
#         self.conv_4 = Conv2D(C_in, C_out - 3 * (C_out // 4), 1, stride=2, padding=0, bias=True)

#     def forward(self, x):
#         out = act(x)
#         conv1 = self.conv_1(out[:,:,:, :])
#         #print(conv1.shape)
#         conv2 = self.conv_2(out[:, :, 1:, :])
#         #print(conv2.shape)
#         conv3 = self.conv_3(out[:, :, :, :])
#         #print(conv3.shape)
#         conv4 = self.conv_4(out[:, :, 1:, :])
#         #print(conv4.shape)
#         out = torch.concat([conv1, conv2, conv3, conv4], 1)
#         return out


class UpSample(nn.Module):
    def __init__(self):
        super(UpSample, self).__init__()
        pass

    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)


class EncCombinerCell(nn.Module):
    def __init__(self, Cin1, Cin2, Cout, cell_type):
        super(EncCombinerCell, self).__init__()
        self.cell_type = cell_type
        Cin = Cin1 + Cin2
        # self.conv = Conv2D(Cin, Cout, kernel_size=1, stride=1, padding=0, bias=True)
        base_conv = nn.Conv2d(Cin2, Cout, kernel_size=1, stride=1, padding=0, bias=True)
        #self.conv_0 = Conv2D(C_in, C_out, kernel_size, stride=stride, padding=padding, bias=True, dilation=dilation)
        # apply weight-norm along the output-channel dim
        self.conv = weight_norm(base_conv, name="weight", dim=0)

    def forward(self, x1, x2):
        x2 = self.conv(x2)
        out = x1 + x2
        return out


# original combiner
class DecCombinerCell(nn.Module):
    def __init__(self, Cin1, Cin2, Cout, cell_type):
        super(DecCombinerCell, self).__init__()
        self.cell_type = cell_type
        Cin = Cin1 + Cin2
        base_conv = nn.Conv2d(Cin, Cout, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv = weight_norm(base_conv, name="weight", dim=0)

    def forward(self, x1, x2):
        out = torch.concat([x1, x2], axis=1)
        out = self.conv(out)
        return out


class ConvBNSwish(nn.Module):
    def __init__(self, Cin, Cout, k=3, stride=1, groups=1, dilation=1):
        padding = dilation * (k - 1) // 2
        super(ConvBNSwish, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(Cin, Cout, kernel_size=k, stride=stride, padding=padding, bias=False, dilation=dilation),
            nn.SyncBatchNorm(num_features=Cout, eps=BN_EPS, momentum=0.05),
            nn.SiLU(),)

    def forward(self, x):
        return self.conv(x)


class SE(nn.Module):
    def __init__(self, Cin, Cout):
        super(SE, self).__init__()
        num_hidden = max(Cout // 16, 4)
        self.se = nn.Sequential(nn.Linear(Cin, num_hidden), nn.ReLU(inplace=True),
                                nn.Linear(num_hidden, Cout), nn.Sigmoid())

    def forward(self, x):
        se = torch.mean(x, dim=[2, 3])
        se = se.view(se.size(0), -1)
        se = self.se(se)
        se = se.view(se.size(0), -1, 1, 1)
        return x * se


class InvertedResidual(nn.Module):
    def __init__(self, Cin, Cout, stride, ex, dil, k, g):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2, -1]

        hidden_dim = int(round(Cin * ex))
        self.use_res_connect = self.stride == 1 and Cin == Cout
        self.upsample = self.stride == -1
        self.stride = abs(self.stride)
        groups = hidden_dim if g == 0 else g

        layers0 = [nn.UpsamplingNearest2d(scale_factor=2)] if self.upsample else []
        layers = [get_batchnorm(Cin, epsilon=BN_EPS, momentum=0.05),
                  ConvBNSwish(Cin, hidden_dim, k=1),
                  ConvBNSwish(hidden_dim, hidden_dim, stride=self.stride, groups=groups, k=k, dilation=dil),
                  nn.Conv2d(hidden_dim, Cout, kernel_size=1, stride=1, padding=0, bias=False),
                  get_batchnorm(Cout, momentum=0.05)]

        layers0.extend(layers)
        self.conv = nn.Sequential(*layers0)

    def forward(self, x):
        return self.conv(x)
