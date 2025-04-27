# -*-Encoding: utf-8 -*-
"""
Authors:
    Li,Yan (liyan22021121@gmail.com)
"""
import torch.nn.functional as F
import torch
import torch.nn as nn
import numpy as np
from .resnet import Res12_Quadratic
from .diffusion_process import GaussianDiffusion, get_beta_schedule
from .encoder import Encoder
from .embedding import DataEmbedding


class diffusion_generate(nn.Module):
    def __init__(self, args):
        super().__init__()
        """
        Two main parts are included, the coupled diffusion process is included in the GaussianDiffusion Module, and the bidirection model.
        """
        self.target_dim = args.target_dim
        self.input_size = args.embedding_dimension
        self.prediction_length = args.prediction_length
        self.seq_length = args.sequence_length
        self.scale = args.scale
        self.rnn = nn.GRU(
            input_size=self.input_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout_rate,
            #batch_first=True,
        )
        self.generative = Encoder(args)
        self.diffusion = GaussianDiffusion(
            self.generative,
            diff_steps=args.diff_steps,
            beta_end=args.beta_end,
            beta_schedule=args.beta_schedule,
            scale = args.scale,
        )
        self.projection = nn.Linear(args.embedding_dimension+args.hidden_size, args.embedding_dimension)
    
    def forward(self, past_time_feat, future_time_feat, t):
        """
        Output the generative results.
        """
        device = next(self.parameters()).device
        #print('past_time_feat', past_time_feat.device,device)
        #device_gen = next(self.generative.parameters()).device
        #print('generative',device_gen)
        assert past_time_feat.device   == device, f"past_time_feat on {past_time_feat.device}"
        assert future_time_feat.device == device, f"future_time_feat on {future_time_feat.device}"
        assert t.device                == device, f"t on {t.device}"
        time_feat, _ = self.rnn(past_time_feat)
        input = torch.cat([time_feat, past_time_feat], axis=-1)
        output, y_noisy, total_c = self.diffusion.log_prob(input, future_time_feat, t)
        return output, y_noisy, total_c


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
        sigmas = get_beta_schedule(args.beta_schedule, args.beta_start, args.beta_end, args.diff_steps)
        alphas = 1.0 - sigmas*0.5
        self.register_buffer('alphas_cumprod', torch.tensor(np.cumprod(alphas, axis=0)))
        self.register_buffer('sqrt_alphas_cumprod', torch.tensor(np.sqrt(np.cumprod(alphas, axis=0))))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.tensor(np.sqrt(1-np.cumprod(alphas, axis=0))))
        self.register_buffer('sigmas', torch.tensor(1. - self.alphas_cumprod))
        
        # The generative bvae model.
        self.diffusion_gen = diffusion_generate(args)
        
        # Input data embedding module.
        self.embedding = DataEmbedding(args.input_dim, args.embedding_dimension, args.freq,
                                           args.dropout_rate)
    
    def extract(self, a, t, x_shape):
        """ extract the t-th element from a"""
        b, *_ = t.shape
        out = a.gather(-1, t)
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
        device = next(self.parameters()).device
        past_time_feat      = past_time_feat.to(device)
        past_time_feat_mark = past_time_feat_mark.to(device)
        future_time_feat    = future_time_feat.to(device)
        t = t.to(device)
        # Embed the original time series.
        input = self.embedding(past_time_feat,  past_time_feat_mark)  # [B, T, *]
        output, y_noisy, total_c = self.diffusion_gen(input, future_time_feat, t) 
        # cr = nn.MSELoss(reduction='mean') 
        # mse_loss=cr(output.sample(), y_noisy)
        # mse_loss.backward()
                #loss1 = - torch.mean(torch.sum(recon, axis=[1, 2, 3]))
        #check_device(self.diffusion_gen, device)
        # Score matching.
        sigmas_t = self.extract(self.sigmas, t, y_noisy.shape)
        y = future_time_feat.unsqueeze(1).float() 
        y_noisy1 = output.sample().float().detach()   # now a leaf, no grad
        y_noisy1 = y_noisy1.requires_grad_(True)
        E = self.score_net(y_noisy1).sum()  
        # print("y_noisy1", y_noisy1.device)
        # print("y", y.device)
        # print("E", E.device)
        grad_x = torch.autograd.grad(E, y_noisy1)[0]
        #print("grad_x", grad_x.device)
        # The Loss of multi-scale score mathching.
        loss = torch.mean(torch.sum(((y-y_noisy1.detach())+grad_x*0.001)**2*sigmas_t, [1,2,3])).float()
        #print('loss', loss.device)
        loss = loss.requires_grad_(True)
        return  output, y_noisy, total_c, loss
    
    def pred(self, x, mark):
        """
        generate the prediction by the trained model.
        Return:
            y: The noisy generative results
            out: Denoised results, remove the noise from y through score matching.
            tc: Total correlations, indicator of extent of disentangling.
        """
        
        input = self.embedding(x, mark)
        x_t, _ = self.diffusion_gen.rnn(input)
        input = torch.cat([x_t, input], axis=-1)
        input = input.unsqueeze(1)

        logits, tc = self.diffusion_gen.generative(input)
        output = self.diffusion_gen.generative.decoder_output(logits)
        
        # The noisy generative results.
        y = output.mu.float()
        
        # Denoising the generatice results
        E = self.score_net(y).sum()
        grad_x = torch.autograd.grad(E, y, create_graph=False)[0]
        out = y - grad_x*0.001
        return y, out, tc
def check_device(model: nn.Module, target_device: torch.device):
    bad = []
    for name, param in model.named_parameters():
        if param.device != target_device:
            bad.append((name, param.device))
    for name, buf in model.named_buffers():
        if buf.device != target_device:
            bad.append((name, buf.device))
    if bad:
        print("FOUND mismatched devices:")
        for name, dev in bad:
            print(f"  {name}: {dev}")
    else:
        print("All parameters and buffers on", target_device)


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

        # Activation parameters
        self.neg_slope = neg_slope
        self.leaky_relu = nn.LeakyReLU(self.neg_slope, True)

        # Module parameters
        self.z_dim = latent_dim
        self.hidden_units = hidden_units
        # theoretically 1 with sigmoid but gives bad results => use 2 and softmax
        out_units = out_units

        # Fully connected layers
        self.lin1 = nn.Linear(self.z_dim, hidden_units)
        self.lin2 = nn.Linear(hidden_units, hidden_units)
        self.lin3 = nn.Linear(hidden_units, hidden_units)
        self.lin4 = nn.Linear(hidden_units, hidden_units)
        self.lin5 = nn.Linear(hidden_units, hidden_units)
        self.lin6 = nn.Linear(hidden_units, out_units)
        self.softmax = nn.Softmax()

    def forward(self, z):

        # Fully connected layers with leaky ReLu activations
        z = self.leaky_relu(self.lin1(z))
        z = self.leaky_relu(self.lin2(z))
        z = self.leaky_relu(self.lin3(z))
        z = self.leaky_relu(self.lin4(z))
        z = self.leaky_relu(self.lin5(z))
        z = self.lin6(z)

        return z
