import copy
import utils
import torch
import numpy as np
from einops import rearrange
import wandb
from sklearn.decomposition import PCA
import torch.nn as nn
import torch.nn.functional as F
from src.models.layers.revin import RevIN
from torch.utils.data import TensorDataset, DataLoader
from utils import  torch_pad_nan


class DiffusionBYOL(torch.nn.Module):
    def __init__(self, encoder, decoder, denoiser, noise_scheduler):
        super().__init__()
        # online network
        self.online_encoder = encoder
        self.denoiser = denoiser
        self.noise_scheduler = noise_scheduler
        self.decoder = decoder
        self.global_step = 0

        self.revin = RevIN(num_features=encoder.channels) 

        # target network
        self.target_encoder = copy.deepcopy(encoder)
        # stop gradient
        for param in self.target_encoder.parameters():
            param.requires_grad = False

    def trainable_parameters(self):
        r"""Returns the parameters that will be updated via an optimizer."""
        return list(self.online_encoder.parameters()) + list(self.denoiser.parameters())

    @torch.no_grad()
    def update_target_network(self, mm):
        r"""Performs a momentum update of the target network's weights.

        Args:
            mm (float): Momentum used in moving average update.
        """
        assert 0.0 <= mm <= 1.0, "Momentum needs to be between 0.0 and 1.0, got %.5f" % mm
        for param_q, param_k in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            param_k.data.mul_(mm).add_(param_q.data, alpha=1. - mm)


    def forward(self, online_x_input, target_x_input,noise_ratio=5, label=None,show=True,logger=None):
        if online_x_input.shape[2]> online_x_input.shape[1]:
            online_x_input=online_x_input.transpose(1,2)
            target_x_input=target_x_input.transpose(1,2)    
        
        
        online_x = self.revin(online_x_input,'norm').transpose(1,2)
        target_x = self.revin(target_x_input,'norm').transpose(1,2)
        #print('online_x', online_x.shape, target_x.shape)
        online_y, pred = self.online_encoder(online_x)
        with torch.no_grad():
            target_y, _ = self.target_encoder(target_x)
            target_y = target_y.detach()
        b, n, c = target_y.shape
        kernel_size = self.denoiser.num_tokens - 1
        target_y_rearrange = rearrange(target_y[:, 1:], "b n c -> b c n ()")
        unfolded_future = torch.nn.functional.unfold(target_y_rearrange, kernel_size=(kernel_size, 1))
        unfolded_future = rearrange(unfolded_future, "b (c k) n -> (b n) k c", k=kernel_size)
        noise = torch.randn(unfolded_future.shape, device=unfolded_future.device)/(kernel_size)
        timesteps = torch.randint(0, self.noise_scheduler.num_timesteps, (unfolded_future.shape[0],), device=unfolded_future.device).long()
        noisy_future = self.noise_scheduler.add_noise(unfolded_future, noise, timesteps)
        online_y_rearrange = rearrange(online_y[:, :-kernel_size], "b n c -> (b n) () c")
        denoiser_input = torch.cat((online_y_rearrange, noisy_future), dim=1)
        pred_noise = self.denoiser(denoiser_input, timesteps) # 128,5,256
        loss = torch.nn.functional.mse_loss(pred_noise[:, 1:], noise)
        reconstructed_online_x = self.decoder(online_y)
        reconstructed_target_x = self.decoder(target_y)
        recon_x =self.revin(reconstructed_online_x.transpose(1,2),'denorm')
        recon_y =self.revin(reconstructed_target_x.transpose(1,2),'denorm')
        decoder_loss = torch.nn.functional.mse_loss(recon_x, online_x_input.detach()) + torch.nn.functional.mse_loss(recon_y, target_x_input.detach())
        #loss = diffusion_loss + decoder_loss
        # noise = torch.eye(c).to(noise.device).unsqueeze(0).unsqueeze(0).expand(noise.shape[0], noise.shape[1], c, c)
        #if verbose:
            # print('online_x', online_x.shape, target_x.shape)
            # print('online_y', online_y.shape, 'target_y', target_y.shape,'online_x', online_x.shape, 'target_x', target_x.shape)
            # print('target_y_after_rearrange', target_y.shape)
            # print('unfolded_future want', unfolded_future.shape)
            # print('timesteps', timesteps.shape)
            # print('unfolded_future_pre', unfolded_future.shape, 'noise', noise.shape, 'timesteps', timesteps.shape)
            # print('reshape_online_y', reshape_online_y.shape)
            # print('noisy_future', noisy_future.shape)
            # print('denoiser_input', denoiser_input.shape)
            # print('pred_noise', pred_noise.shape)
            # print('denoiser_input', denoiser_input.shape)
            # logger.experiment.log({"diffusion_loss":loss, "decoder_loss": decoder_loss})
        if show and logger is not None:
            forward_frame, backward_frame, reconstruct_forward_frame, reconstruct_backward_frame =[], [], [], []
            #reconstructed = F.fold(unfolded_future, output_size=(32, 1), kernel_size=(kernel_size, 1))
            with torch.inference_mode():
                selected_sample=target_y_rearrange[0]
                sample_online_y_rearrange = rearrange(online_y[0, :-kernel_size], "n c -> ( n) () c")
                first_token= target_y[0, 0].unsqueeze(-1)
                select_feature = F.unfold(selected_sample, kernel_size=(kernel_size, 1)).unsqueeze(0)
                select_feature = rearrange(select_feature, "1 (c k) n -> (1 n) k c", k=kernel_size)
                recover_feature = torch.cat((first_token, selected_sample.squeeze().squeeze()), dim=1).transpose(0, 1).unsqueeze(0)
                
                #_, vq_feature_recover,_,_,_ = self.vq_layer(recover_feature) 
                reconstructed_line =(self.decoder(recover_feature)).cpu().detach().numpy().squeeze()
                #print('reconstructed_line', reconstructed_line.shape)
                #input_pca = PCA(n_components=2)
                combined_lines = np.vstack([reconstructed_line, target_x[0].cpu().detach().numpy().squeeze()]).transpose(0,1)
                #input_combined_pca = input_pca.fit_transform(combined_lines)
                #print('combined_lines', combined_lines.shape)
                reconstruct_img=utils.trajectory_to_image(combined_lines[:combined_lines.shape[0]//2],f'Reconstructed line')
                original_img=utils.trajectory_to_image(combined_lines[combined_lines.shape[0]//2:],f'Original line')                
                # print('reconstructed_line_final', reconstructed_line.shape)
                # print('select_feature', select_feature.shape)
                all_latent_features = []
                noise=torch.randn_like(select_feature, device=select_feature.device)
                for tau in range(self.noise_scheduler.num_timesteps):
                    tau_idx=torch.tensor([tau]).to(select_feature.device)
                    noisy_future_tau = self.noise_scheduler.add_noise(select_feature, noise, tau_idx)*noise_ratio#/(kernel_size)
                    denoiser_sample_input = torch.cat((sample_online_y_rearrange, noisy_future_tau), dim=1)                  
                    #print('denoiser_sample_input',denoiser_sample_input.shape)
                    tau_idx = tau_idx.expand(denoiser_sample_input.shape[0])
                    pred_noise_tau = self.denoiser(denoiser_sample_input, tau_idx)
                    #print('pred_noise_tau_12',pred_noise_tau.shape)
                    noisy_future_tau=rearrange(noisy_future_tau, "n k c -> 1 (k c) n", k=kernel_size)
                    folded_feature=F.fold(noisy_future_tau, output_size=(n-1, 1), kernel_size=(kernel_size, 1)).squeeze().squeeze()
                    #print('noisy_future_tau1',folded_feature.shape,'first_token',first_token.shape)                    
                    recover_feature_forward = torch.cat((first_token, folded_feature.squeeze()), dim=1).transpose(0, 1).unsqueeze(0)
                    #_, vq_feature_forward,_,_,_  = self.vq_layer(recover_feature_forward)
                    reconstructed_forward =self.decoder(recover_feature_forward)
                    all_latent_features.append(recover_feature_forward.detach().cpu().numpy())
                    #print('yes,forward features done')
                    #print('pred_noise_tau_13',pred_noise_tau.shape)
                    pred_noise_tau = rearrange(pred_noise_tau[:,1:,:], "n k c -> 1 (k c) n", k=kernel_size)
                    #print('pred_noise_tau_14',pred_noise_tau.shape)
                    folded_pred=F.fold(pred_noise_tau, output_size=(32, 1), kernel_size=(kernel_size, 1))
                    # print('folded_pred',folded_pred.shape)
                    recover_feature_backward = torch.cat((first_token,folded_pred.squeeze()), dim=1).transpose(0, 1).unsqueeze(0)
                    #_, vq_feature_backward,_,_,_  = self.vq_layer(recover_feature_backward)
                    reconstructed_backward =self.decoder(recover_feature_backward)
                    all_latent_features.append(recover_feature_backward.detach().cpu().numpy())

                        #print('reconstructed_forward', reconstructed_forward.shape)
                    reconstruct_forward_frame.append(utils.trajectory_to_image(reconstructed_forward.cpu().detach().numpy().squeeze(),f'Reconstructed Forward step: {tau}'))
                    reconstruct_backward_frame.append(utils.trajectory_to_image(reconstructed_backward.cpu().detach().numpy().squeeze(),f'Reconstructed Backward step: {50-tau}'))
                
                # Combine all latent features for PCA
                all_latent_features_np = np.vstack(all_latent_features)
                n_samples, seq_length, n_features = all_latent_features_np.shape
                all_latent_features_2d = all_latent_features_np.reshape(-1, n_features)  # Shape (100*5, 256)
                latent_pca = PCA(n_components=2)
                all_latent_features_pca = latent_pca.fit_transform(all_latent_features_2d)  # Shape (100*5, 2)
                latent_combined_pca = all_latent_features_pca.reshape(n_samples, seq_length, -1)  # Shape (100, 5, 2)

                forward_indices = np.arange(0, len(latent_combined_pca), 2)
                backward_indices = np.arange(1, len(latent_combined_pca), 2)

                for tau in range(self.noise_scheduler.num_timesteps):
                    # For forward trajectory
                    image_forward = latent_combined_pca[forward_indices[tau]]
                    forward_frame.append(utils.latent_trajectory_to_image(image_forward, f'Forward step: {tau}'))

                    # For backward trajectory
                    image_backward = latent_combined_pca[backward_indices[tau]]
                    backward_frame.append(utils.latent_trajectory_to_image(image_backward, f'Backward step: {50 - tau}'))
                
                backward_frame.reverse()
                reconstruct_backward_frame.reverse()
                forward_frame_np=np.stack(forward_frame, axis=0)
                backward_frame_np=np.stack(backward_frame, axis=0)
                forward_video = utils.images_to_video(forward_frame_np)
                backward_video = utils.images_to_video(backward_frame_np)

                reconstruct_forward_frame_np=np.stack(reconstruct_forward_frame, axis=0)
                reconstruct_backward_frame_np=np.stack(reconstruct_backward_frame, axis=0)
                reconstruct_forward_video = utils.images_to_video(reconstruct_forward_frame_np)
                reconstruct_backward_video = utils.images_to_video(reconstruct_backward_frame_np)
                logger.experiment.log({"Latent and reconstructed path":[forward_video,backward_video, reconstruct_forward_video,reconstruct_backward_video]})
                logger.log_image("Input path", caption=["Original","Reconstructed"], images=[original_img,reconstruct_img])
        
        if label is not None:
            #print('recon_x', recon_x.shape, 'label', label.shape)
            loss_linear_eval = torch.nn.functional.cross_entropy(pred, label)
            return loss, loss_linear_eval, pred,decoder_loss

            #loss_linear_eval = torch.nn.functional.mse_loss(recon_x[:,-label.shape[1]:,:], label)
            #return loss, loss_linear_eval, recon_x[:,-label.shape[1]:,:],decoder_loss
        return loss
    
    def encode(self, data, mask=None, encoding_window=None, causal=False, sliding_length=None, sliding_padding=0, batch_size=None):
        ''' Compute representations using the model.
        
        Args:
            data (numpy.ndarray): This should have a shape of (n_instance, n_timestamps, n_features). All missing data should be set to NaN.
            mask (str): The mask used by encoder can be specified with this parameter. This can be set to 'binomial', 'continuous', 'all_true', 'all_false' or 'mask_last'.
            encoding_window (Union[str, int]): When this param is specified, the computed representation would the max pooling over this window. This can be set to 'full_series', 'multiscale' or an integer specifying the pooling kernel size.
            causal (bool): When this param is set to True, the future informations would not be encoded into representation of each timestamp.
            sliding_length (Union[int, NoneType]): The length of sliding window. When this param is specified, a sliding inference would be applied on the time series.
            sliding_padding (int): This param specifies the contextual data length used for inference every sliding windows.
            batch_size (Union[int, NoneType]): The batch size used for inference. If not specified, this would be the same batch size as training.
            
        Returns:
            repr: The representations for data.
        '''
        assert self.online_encoder is not None, 'please train or load a net first'
        assert data.ndim == 3
        if batch_size is None:
            batch_size = 128#self.batch_size
        n_samples, ts_l, _ = data.shape

        org_training = self.online_encoder.training
        self.online_encoder.eval()
        
        dataset = TensorDataset(torch.from_numpy(data).to(torch.float))
        loader = DataLoader(dataset, batch_size=batch_size)
        
        with torch.no_grad():
            output = []
            for batch in loader:
                x = batch[0]
                if sliding_length is not None:
                    reprs = []
                    if n_samples < batch_size:
                        calc_buffer = []
                        calc_buffer_l = 0
                    for i in range(0, ts_l, sliding_length):
                        l = i - sliding_padding
                        r = i + sliding_length + (sliding_padding if not causal else 0)
                        x_sliding = torch_pad_nan(
                            x[:, max(l, 0) : min(r, ts_l)],
                            left=-l if l<0 else 0,
                            right=r-ts_l if r>ts_l else 0,
                            dim=1
                        )
                        if n_samples < batch_size:
                            if calc_buffer_l + n_samples > batch_size:
                                out = self._eval_with_pooling(
                                    torch.cat(calc_buffer, dim=0),
                                    mask,
                                    slicing=slice(sliding_padding, sliding_padding+sliding_length),
                                    encoding_window=encoding_window
                                )
                                reprs += torch.split(out, n_samples)
                                calc_buffer = []
                                calc_buffer_l = 0
                            calc_buffer.append(x_sliding)
                            calc_buffer_l += n_samples
                        else:
                            out = self._eval_with_pooling(
                                x_sliding,
                                mask,
                                slicing=slice(sliding_padding, sliding_padding+sliding_length),
                                encoding_window=encoding_window
                            )
                            reprs.append(out)

                    if n_samples < batch_size:
                        if calc_buffer_l > 0:
                            out = self._eval_with_pooling(
                                torch.cat(calc_buffer, dim=0),
                                mask,
                                slicing=slice(sliding_padding, sliding_padding+sliding_length),
                                encoding_window=encoding_window
                            )
                            reprs += torch.split(out, n_samples)
                            calc_buffer = []
                            calc_buffer_l = 0
                    
                    out = torch.cat(reprs, dim=1)
                    if encoding_window == 'full_series':
                        out = F.max_pool1d(
                            out.transpose(1, 2).contiguous(),
                            kernel_size = out.size(1),
                        ).squeeze(1)
                else:
                    out = self._eval_with_pooling(x, mask, encoding_window=encoding_window)
                    if encoding_window == 'full_series':
                        out = out.squeeze(1)
                        
                output.append(out)
                
            output = torch.cat(output, dim=0)
            
        self.net.train(org_training)
        return output.numpy()

    def _eval_with_pooling(self, x,mask=None, slicing=None, encoding_window=None):
        out,pred = self.online_encoder(x,mask)#x.to(device, non_blocking=True), mask)
        if encoding_window == 'full_series':
            if slicing is not None:
                out = out[:, slicing]
            out = F.max_pool1d(
                out.transpose(1, 2),
                kernel_size = out.size(1),
            ).transpose(1, 2)
            
        elif isinstance(encoding_window, int):
            out = F.max_pool1d(
                out.transpose(1, 2),
                kernel_size = encoding_window,
                stride = 1,
                padding = encoding_window // 2
            ).transpose(1, 2)
            if encoding_window % 2 == 0:
                out = out[:, :-1]
            if slicing is not None:
                out = out[:, slicing]
            
        elif encoding_window == 'multiscale':
            p = 0
            reprs = []
            while (1 << p) + 1 < out.size(1):
                t_out = F.max_pool1d(
                    out.transpose(1, 2),
                    kernel_size = (1 << (p + 1)) + 1,
                    stride = 1,
                    padding = 1 << p
                ).transpose(1, 2)
                if slicing is not None:
                    t_out = t_out[:, slicing]
                reprs.append(t_out)
                p += 1
            out = torch.cat(reprs, dim=-1)
            
        else:
            if slicing is not None:
                out = out[:, slicing]
            
        return out.cpu()
# class DiffusionBYOL_v0(torch.nn.Module):
#     def __init__(self, encoder, denoiser, noise_scheduler):
#         super().__init__()
#         # online network
#         self.online_encoder = encoder
#         self.denoiser = denoiser
#         self.noise_scheduler = noise_scheduler
#         self.global_step = 0
#         # target network
#         self.target_encoder = copy.deepcopy(encoder)

#         # stop gradient
#         for param in self.target_encoder.parameters():
#             param.requires_grad = False

#     def trainable_parameters(self):
#         r"""Returns the parameters that will be updated via an optimizer."""
#         return list(self.online_encoder.parameters()) + list(self.denoiser.parameters())

#     @torch.no_grad()
#     def update_target_network(self, mm):
#         r"""Performs a momentum update of the target network's weights.

#         Args:
#             mm (float): Momentum used in moving average update.
#         """
#         assert 0.0 <= mm <= 1.0, "Momentum needs to be between 0.0 and 1.0, got %.5f" % mm
#         for param_q, param_k in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
#             param_k.data.mul_(mm).add_(param_q.data, alpha=1. - mm)

#     def forward(self, online_x, target_x, label=None):
#         # forward online network
#         online_y, pred = self.online_encoder(online_x)

#         # forward target network
#         with torch.no_grad():
#             target_y, _ = self.target_encoder(target_x)
#             target_y = target_y.detach()

#         b, n, c = target_y.shape
#         #print('b, n, c', b, n, c)
#         kernel_size = self.denoiser.num_tokens - 1
#         target_y = rearrange(target_y[:, 1:], "b n c -> b c n ()")
#         unfolded_future = torch.nn.functional.unfold(target_y, kernel_size=(kernel_size, 1))
#         unfolded_future = rearrange(unfolded_future, "b (c k) n -> (b n) k c", k=kernel_size)
#         # add noise
#         noise = torch.randn(unfolded_future.shape, device=unfolded_future.device)/(c*kernel_size*n*b)
#         #noise = torch.eye(c).to(noise.device).unsqueeze(0).unsqueeze(0).expand(noise.shape[0], noise.shape[1], c, c)
#         #print('unfolded_future', unfolded_future.shape)
#         timesteps = torch.randint(0, self.noise_scheduler.num_timesteps, (unfolded_future.shape[0],), device=unfolded_future.device).long()
#         noisy_future = self.noise_scheduler.add_noise(unfolded_future, noise, timesteps)
#         # print('noisy_future max', noisy_future.max(),noisy_future.min())
#         # prepare input
#         reshape_online_y = rearrange(online_y[:, :-kernel_size], "b n c -> (b n) () c")
#         denoiser_input = torch.cat((reshape_online_y, noisy_future), dim=1)
#         pred_noise = self.denoiser(denoiser_input, timesteps)
#         # loss
#         loss = torch.nn.functional.mse_loss(pred_noise[:, 1:], noise)
#         #loss = torch.nn.functional.cosine_similarity(pred_noise[:, 1:], noise).mean()
#         #loss = torch.nn.functional.cosine_similarity(pred_noise[:, 1:], noise, dim=-1).sum()
#         #print('loss.shape is',noise.shape)

#         if label is not None:
#             loss_linear_eval = torch.nn.functional.cross_entropy(pred, label)
#             return loss, loss_linear_eval, pred

#         return loss