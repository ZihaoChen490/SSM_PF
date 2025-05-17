# -*-Encoding: utf-8 -*-
"""
Description:
    The model architecture of the bidirectional vae.
    Note: Parts of the code are borrowed from 'https://github.com/NVlabs/NVAE'
Authors:
    Li,Yan (liyan22021121@gmail.com)
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .neural_operations import (
    OPS,
    Conv2D,
    DecCombinerCell,
    EncCombinerCell,
    get_skip_connection,
)
from .utils import (
    get_arch_cells,
    get_input_size,
    get_stride_for_cell_type,
    groups_per_scale,
)


class Cell(nn.Module):
    def __init__(self, Cin, Cout, cell_type, arch, use_se):
        super(Cell, self).__init__()
        self.cell_type = cell_type
        stride = get_stride_for_cell_type(self.cell_type)
        self.skip = get_skip_connection(Cin, stride, channel_mult=2)
        self.use_se = use_se
        self._num_nodes = len(arch)
        self._ops = nn.ModuleList()
        for i in range(self._num_nodes):
            stride = get_stride_for_cell_type(self.cell_type) if i == 0 else 1
            if i == 0:
                primitive = arch[i]
                op = OPS[primitive](Cin, Cout, stride)
            else:
                primitive = arch[i]
                op = OPS[primitive](Cout, Cout, stride)
            self._ops.append(op)
        # SE

    def forward(self, s):
        skip = self.skip(s)
        for i in range(self._num_nodes):
            s = self._ops[i](s)
        return skip + 0.1 * s


def soft_clamp1(x):
    return torch.tanh(x / 1.0) * 1.0


def sample_normal_jit(mu, sigma):
    # dist = torch.distribution.Normal(0, 1)
    # eps = dist.sample(shape=mu.shape).cuda()
    eps = torch.randn_like(mu)
    z = mu + torch.exp(0.5 * sigma) * eps
    return z, eps


class Normal(object):
    def __init__(self, mu, log_sigma, temp=1.0):
        # mu, log_sigma come in as CUDA tensors (after model.to(device))
        self.mu = soft_clamp1(mu)  # [B, C, H, W]
        log_sigma = soft_clamp1(log_sigma)  # [B, C, H, W]
        self.sigma = torch.exp(log_sigma)  # [B, C, H, W]
        if temp != 1.0:
            self.sigma = self.sigma * temp

    def sample(self):
        return sample_normal_jit(self.mu, self.sigma)

    def sample_given_eps(self, eps):
        return eps * self.sigma + self.mu

    def log_p(self, samples):
        """
        Compute log‐probability of `samples` under N(self.mu, self.sigma^2).
        Ensures the constant term lives on the same device & dtype as sigma.
        """
        # if not (samples.device == self.mu.device == self.sigma.device):
        #     raise RuntimeError(
        #             f"Device mismatch in Normal.log_p: "
        #             f"samples on {samples.device}, mu on {self.mu.device}, sigma on {self.sigma.device}"
        #         )
        # 1) create the normalization constant on the right device
        const = -0.5 * torch.log(
            torch.tensor(2 * math.pi, device=self.sigma.device, dtype=self.sigma.dtype)
        )
        # 2) standardize
        normalized = (samples - self.mu) / self.sigma
        # 3) compute elementwise log‐prob
        #    −0.5 * normalized^2 + const − log(sigma)
        log_p = -0.5 * normalized.pow(2) + const - torch.log(self.sigma)
        # print('log_p:', log_p.device)
        return log_p

    def kl(self, normal_dist):
        # unchanged
        term1 = (self.mu - normal_dist.mu) / normal_dist.sigma
        term2 = self.sigma / normal_dist.sigma
        return 0.5 * (term1.pow(2) + term2.pow(2)) - 0.5 - torch.log(term2)


class NormalDecoder:
    def __init__(self, mu, log_sigma):
        self.mu = mu
        self.log_sigma = log_sigma
        self.dist = Normal(mu, log_sigma)

    def log_prob(self, samples):
        assert self.mu.device == samples.device == self.log_sigma.device
        return self.dist.log_p(samples)

    def sample(
        self,
    ):
        x, _ = self.dist.sample()
        return x


def log_density_gaussian(sample, mu, logvar):
    """Calculates log density of a Gaussian.
    Parameters
    ----------
    x: Tensor or np.ndarray or float
        Value at which to compute the density.
    mu: Tensor or np.ndarray or float
        Mean.
    logvar: Tensor or np.ndarray or float
        Log variance.
    """
    device = sample.device
    const = -0.5 * torch.log(
        torch.tensor(2 * math.pi, device=sample.device, dtype=sample.dtype)
    )

    # we clamp mu and logvar into [-1, 1].
    mu = soft_clamp1(mu)
    logvar = soft_clamp1(logvar)

    normalization = const - 0.5 * logvar
    inv_var = torch.exp(-logvar)
    log_density = normalization - 0.5 * ((sample - mu) ** 2 * inv_var)
    log_qz = torch.logsumexp(torch.sum(log_density, [2, 3]), axis=1, keepdim=False)
    log_prod_qzi = torch.logsumexp(log_density, axis=1, keepdim=False).sum((1, 2))

    loss_p_z = log_qz - log_prod_qzi

    # The obtained loss_p_z need to scale again to avoid anomal data points.
    loss_p_z = (
        (loss_p_z - torch.min(loss_p_z)) / (torch.max(loss_p_z) - torch.min(loss_p_z))
    ).mean()

    return loss_p_z


class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()

        self.channel_mult = args.channel_mult
        self.mult = args.mult
        self.prediction_length = args.prediction_length
        self.num_preprocess_blocks = args.num_preprocess_blocks
        self.num_preprocess_cells = args.num_preprocess_cells
        self.num_channels_enc = args.num_channels_enc
        self.arch_instance = get_arch_cells(args.arch_instance)
        self.stem = Conv2D(1, args.num_channels_enc, 3, padding=1, bias=True)
        self.num_latent_per_group = args.num_latent_per_group

        self.num_channels_dec = args.num_channels_dec
        self.groups_per_scale = args.groups_per_scale
        self.num_postprocess_blocks = args.num_postprocess_blocks
        self.num_postprocess_cells = args.num_postprocess_cells
        self.use_se = False
        self.input_size = args.embedding_dimension
        self.hidden_size = args.hidden_size
        self.projection = nn.Linear(
            args.embedding_dimension + args.hidden_size, args.target_dim
        )

        c_scaling = self.channel_mult ** (self.num_preprocess_blocks)  # 4
        spatial_scaling = 2 ** (self.num_preprocess_blocks)  # 4

        prior_ftr0_size = (
            int(c_scaling * self.num_channels_dec),
            args.prediction_length // spatial_scaling,
            (args.embedding_dimension + args.hidden_size + 1) // spatial_scaling,
        )
        # self.prior_ftr0 = torch.tensor(torch.rand(prior_ftr0_size), requires_grad=False)
        self.register_buffer(
            "prior_ftr0", torch.rand(prior_ftr0_size, requires_grad=False)
        )
        self.z0_size = [
            self.num_latent_per_group,
            args.prediction_length // spatial_scaling,
            (args.embedding_dimension + args.hidden_size + 1) // spatial_scaling,
        ]

        self.pre_process = self.init_pre_process(args.mult)
        self.enc_tower = self.init_encoder_tower(self.mult)
        self.enc0 = nn.Sequential(
            nn.ELU(),
            Conv2D(
                self.num_channels_enc * self.mult,
                self.num_channels_enc * self.mult,
                kernel_size=1,
                bias=True,
            ),
            nn.ELU(),
        )

        self.enc_sampler, self.dec_sampler = self.init_sampler(self.mult)
        self.dec_tower = self.init_decoder_tower(self.mult)

        self.post_process = self.init_post_process(self.mult)
        self.image_conditional = nn.Sequential(
            nn.ELU(),
            Conv2D(int(self.num_channels_dec * self.mult), 2, 3, padding=1, bias=True),
        )
        self.rnn = nn.GRU(
            input_size=args.sequence_length,
            hidden_size=args.prediction_length,
            num_layers=args.num_layers,
            dropout=args.dropout_rate,
        )

    def init_pre_process(self, mult):
        # the preprocess module.
        pre_process = nn.ModuleList()
        for b in range(self.num_preprocess_blocks):
            for c in range(self.num_preprocess_cells):
                if c == self.num_preprocess_cells - 1:
                    arch = self.arch_instance["down_pre"]
                    num_ci = int(self.num_channels_enc * mult)
                    num_co = int(self.channel_mult * num_ci)
                    cell = Cell(
                        num_ci,
                        num_co,
                        cell_type="down_pre",
                        arch=arch,
                        use_se=self.use_se,
                    )
                    mult = self.channel_mult * mult
                else:
                    arch = self.arch_instance["normal_pre"]
                    num_c = self.num_channels_enc * mult
                    cell = Cell(
                        num_c,
                        num_c,
                        cell_type="normal_pre",
                        arch=arch,
                        use_se=self.use_se,
                    )
                pre_process.append(cell)
        self.mult = mult
        return pre_process

    def init_encoder_tower(self, mult):
        # create encoder tower
        enc_tower = nn.ModuleList()
        for g in range(self.groups_per_scale):
            arch = self.arch_instance["normal_enc"]
            num_c = int(self.num_channels_enc * mult)
            cell = Cell(
                num_c, num_c, cell_type="normal_enc", arch=arch, use_se=self.use_se
            )
            enc_tower.append(cell)
            # add encoder combiner
            if not (g == self.groups_per_scale - 1):
                num_ce = int(self.num_channels_enc * mult)
                num_cd = int(self.num_channels_dec * mult)
                cell = EncCombinerCell(num_ce, num_cd, num_ce, cell_type="combiner_enc")
                enc_tower.append(cell)
            # down cells after finishing a scale
        self.mult = mult
        return enc_tower

    def init_decoder_tower(self, mult):
        # create decoder tower
        dec_tower = nn.ModuleList()
        for g in range(self.groups_per_scale):
            num_c = int(self.num_channels_dec * mult)
            if not (g == 0):
                arch = self.arch_instance["normal_dec"]
                cell = Cell(
                    num_c, num_c, cell_type="normal_dec", arch=arch, use_se=self.use_se
                )
                dec_tower.append(cell)
            # print(num_c)
            cell = DecCombinerCell(
                num_c, self.num_latent_per_group, num_c, cell_type="combiner_dec"
            )
            dec_tower.append(cell)
            # down cells after finishing a scale
        self.mult = mult
        return dec_tower

    def init_sampler(self, mult):
        enc_sampler = nn.ModuleList()
        dec_sampler = nn.ModuleList()
        for g in range(self.groups_per_scale):
            # build mu, sigma generator for encoder
            num_c = int(self.num_channels_enc * mult)
            cell = Conv2D(
                num_c,
                2 * self.num_latent_per_group,
                kernel_size=3,
                padding=1,
                bias=True,
            )
            enc_sampler.append(cell)
            if g != 0:
                num_c = int(self.num_channels_dec * mult)
                cell = nn.Sequential(
                    nn.ELU(),
                    Conv2D(
                        num_c,
                        2 * self.num_latent_per_group,
                        kernel_size=1,
                        padding=0,
                        bias=True,
                    ),
                )
                dec_sampler.append(cell)
        mult = mult / self.channel_mult
        # self.mult = mult
        return enc_sampler, dec_sampler

    def init_post_process(self, mult):
        post_process = nn.ModuleList()
        for b in range(self.num_postprocess_blocks):
            for c in range(self.num_postprocess_cells):
                if c == 0:
                    arch = self.arch_instance["up_post"]
                    num_ci = int(self.num_channels_dec * mult)
                    num_co = int(num_ci / self.channel_mult)
                    cell = Cell(
                        num_ci,
                        num_co,
                        cell_type="up_post",
                        arch=arch,
                        use_se=self.use_se,
                    )
                    mult = mult / self.channel_mult
                else:
                    arch = self.arch_instance["normal_post"]
                    num_c = int(self.num_channels_dec * mult)
                    cell = Cell(
                        num_c,
                        num_c,
                        cell_type="normal_post",
                        arch=arch,
                        use_se=self.use_se,
                    )
                post_process.append(cell)
        self.mult = mult
        return post_process

    def forward(self, x):
        s = self.stem(2 * x - 1.0)

        for cell in self.pre_process:
            s = cell(s)

        combiner_cells_enc = []
        combiner_cells_s = []
        all_z = []
        for cell in self.enc_tower:
            if cell.cell_type == "combiner_enc":
                combiner_cells_enc.append(cell)
                combiner_cells_s.append(s)
            else:
                s = cell(s)
        combiner_cells_enc.reverse()
        combiner_cells_s.reverse()
        idx_dec = 0
        ftr = self.enc0(s)  # conv
        param0 = self.enc_sampler[idx_dec](ftr)  # another conv2d
        mu_q, log_sig_q = torch.chunk(param0, 2, axis=1)
        dist = Normal(mu_q, log_sig_q)  # for the first approx. posterior
        z, _ = dist.sample()  # z_0
        all_z.append(z)
        loss_qz = log_density_gaussian(z, mu_q, log_sig_q)
        idx_dec = 0
        s = self.prior_ftr0.unsqueeze(0)  # random value
        batch_size = z.shape[0]
        s = s.expand((batch_size, -1, -1, -1))
        total_c = torch.tensor(0.0, device=z.device)
        for cell in self.dec_tower:
            if cell.cell_type == "combiner_dec":
                if idx_dec > 0:
                    ftr = combiner_cells_enc[idx_dec - 1](
                        combiner_cells_s[idx_dec - 1], s
                    )
                    param = self.enc_sampler[idx_dec](ftr)
                    mu_q, log_sig_q = torch.chunk(param, 2, axis=1)

                    dist = Normal(mu_q, log_sig_q)  # The gaussial distribution
                    z, _ = dist.sample()
                    # sample from the distribution to gennerate z_n
                    all_z.append(z)
                    loss_qz = log_density_gaussian(z, mu_q, log_sig_q)
                    total_c += loss_qz

                s = cell(s, z)
                idx_dec += 1
            else:
                s = cell(s)

        for cell in self.post_process:
            s = cell(s)
        logits = self.image_conditional(s)

        logits = self.projection(logits[..., -(self.input_size + self.hidden_size) :])
        total_c = total_c / idx_dec

        return logits, total_c

    def decoder_output(self, logits):
        B, C, H, W = logits.shape
        num_c = C // 2
        mu = logits[:, :num_c, :, :]
        log_sigma = logits[:, num_c:, :, :]
        sigma = torch.exp(log_sigma) + 1e-2

        return mu, log_sigma
