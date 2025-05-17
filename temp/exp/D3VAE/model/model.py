# -*-Encoding: utf-8 -*-
"""
Authors:
    Li,Yan (liyan22021121@gmail.com)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.diffusion_process import GaussianDiffusion, get_beta_schedule
from model.embedding import DataEmbedding
from model.encoder import Encoder, NormalDecoder
from model.resnet import Res12_Quadratic


class diffusion_generate(nn.Module):
    def __init__(self, args):
        super().__init__()
        """
        Two main parts are included, the coupled diffusion process is included in the GaussianDiffusion Module, and the bidirection model.
        """
        emb_dim = args.embedding_dimension

        self.input_size = emb_dim
        self.target_dim = args.target_dim
        self.prediction_length = args.prediction_length
        self.seq_length = args.sequence_length
        self.scale = args.scale

        self.rnn = nn.GRU(
            input_size=self.input_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout_rate,
        )

        self.generative = Encoder(args)

        self.diffusion = GaussianDiffusion(
            self.generative,
            diff_steps=args.diff_steps,
            beta_end=args.beta_end,
            beta_schedule=args.beta_schedule,
            scale=args.scale,
        )

        self.projection = nn.Linear(emb_dim + args.hidden_size, emb_dim)

    def forward(self, past_time_feat, future_time_feat, t):
        """
        Output the generative results.
        """
        time_feat, _ = self.rnn(past_time_feat)
        input = torch.cat([time_feat, past_time_feat], axis=-1)

        mu, log_sigma, y_noisy, total_c = self.diffusion.log_prob(
            input, future_time_feat, t
        )
        return mu, log_sigma, y_noisy, total_c

    def pred(self, time_feat):
        """
        Output the generative results.
        """

        input, _ = self.rnn(time_feat)
        input = torch.cat([input, time_feat], axis=-1)
        input = input.unsqueeze(1)

        logits, tc = self.generative(input)
        mu, log_sigma = self.generative.decoder_output(logits)
        return mu, log_sigma, tc


class denoise_net(nn.Module):
    def __init__(self, args):
        super().__init__()
        """
        The whole model architecture consists of three main parts, the coupled diffusion process and the generative model are 
         included in diffusion_generate module, an resnet is used to calculate the scores.
        """
        # ResNet that used to calculate the scores.
        self.score_net = Res12_Quadratic(1, 64, 32, normalize=False, AF=nn.ELU())

        # Generate the diffusion schedule.
        sigmas = get_beta_schedule(
            args.beta_schedule, args.beta_start, args.beta_end, args.diff_steps
        )
        alphas = 1.0 - sigmas * 0.5
        alphas_cumprod = torch.tensor(np.cumprod(alphas, axis=0))
        sqrt_alphas_cumprod = torch.tensor(np.sqrt(np.cumprod(alphas, axis=0)))
        sqrt_one_minus_alphas_cumprod = torch.tensor(
            np.sqrt(1 - np.cumprod(alphas, axis=0))
        )
        sigmas = torch.tensor(1.0 - alphas_cumprod)

        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", sqrt_alphas_cumprod)
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod
        )
        self.register_buffer("sigmas", sigmas)

        # The generative bvae model.
        self.diffusion_gen = diffusion_generate(args)

        # Input data embedding module.
        self.embedding = DataEmbedding(
            args.input_dim, args.embedding_dimension, args.freq, args.dropout_rate
        )

    def extract(self, a, t, x_shape):
        """extract the t-th element from a"""
        out = a.gather(-1, t)
        b = t.shape[0]
        return out.reshape((b, *((1,) * (len(x_shape) - 1)))).to(a.device)

    def forward(self, past_time_feat, past_time_feat_mark, future_time_feat, t):
        """
        Params:
           past_time_feat: Tensor
               the input time series.
           mark: Tensor
               the time feature mark.
           future_time_feat: Tensor
               the target time series.
           t: Tensor
             the diffusion step.
        -------------
        return:
           output: Tensor
               The gauaaian distribution of the generative results.
           y_noisy: Tensor
               The diffused target.
           total_c: Float
               Total correlation of all the latent variables in the BVAE, used for disentangling.
           loss: Float
               The loss of score matching.
        """
        # Embed the original time series.
        input = self.embedding(past_time_feat, past_time_feat_mark)  # [B, T, *]

        mu, log_sigma, y_noisy, total_c = self.diffusion_gen(input, future_time_feat, t)
        dec = NormalDecoder(mu, log_sigma)

        # Score matching.
        sigmas_t = self.extract(self.sigmas, t, y_noisy.shape)
        y = future_time_feat.unsqueeze(1).float()

        y_noisy1 = dec.sample().float().detach()  # now a leaf, no grad
        y_noisy1 = y_noisy1.requires_grad_(True)

        E = self.score_net(y_noisy1).sum()
        grad_x = torch.autograd.grad(E, y_noisy1)[0]

        # The Loss of multi-scale score mathching.
        y_diff = y - y_noisy1.detach()
        l = (y_diff + grad_x * 0.001) ** 2 * sigmas_t
        loss = torch.mean(torch.sum(l, [1, 2, 3])).float()
        loss = loss.requires_grad_(True)

        recon = dec.log_prob(y_noisy)
        sample = dec.sample()

        return recon, sample, y_noisy, total_c, loss

    def pred(self, x, mark):
        """
        generate the prediction by the trained model.
        Return:
            y: The noisy generative results
            out: Denoised results, remove the noise from y through score matching.
            tc: Total correlations, indicator of extent of disentangling.
        """
        # Embed the original time series.
        input = self.embedding(x, mark)

        # extract and instanciating the parameters of the generative model
        mu, log_sigma, tc = self.diffusion_gen.pred(input)
        dec = NormalDecoder(mu, log_sigma)

        # The noisy generative results.
        y = dec.mu.float()

        # Denoising the generatice results
        E = self.score_net(y).sum()
        grad_x = torch.autograd.grad(E, y, create_graph=False)[0]
        out = y - grad_x * 0.001
        return y, out, tc


class Discriminator(nn.Module):
    def __init__(self, neg_slope=0.2, latent_dim=10, hidden_units=1000, out_units=2):
        """Discriminator proposed in [1].
        Params:
        neg_slope: float
            Hyperparameter for the Leaky ReLu
        latent_dim : int
            Dimensionality of latent variables.
        hidden_units: int
            Number of hidden units in the MLP
        Model Architecture
        ------------
        - 6 layer multi-layer perceptron, each with 1000 hidden units
        - Leaky ReLu activations
        - Output 2 logits
        References:
            [1] Kim, Hyunjik, and Andriy Mnih. "Disentangling by factorising."
            arXiv preprint arXiv:1802.05983 (2018).
        """
        super(Discriminator, self).__init__()

        self.z_dim = latent_dim
        self.hidden_units = hidden_units

        layers = []

        layers.append(nn.Linear(latent_dim, hidden_units))
        layers.append(nn.LeakyReLU(negative_slope=neg_slope, inplace=True))

        for _ in range(4):
            layers.append(nn.Linear(hidden_units, hidden_units))
            layers.append(nn.LeakyReLU(negative_slope=neg_slope, inplace=True))

        layers.append(nn.Linear(hidden_units, out_units))

        # should be handdled at the level of the loss zith CE
        layers.append(nn.Softmax())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)
