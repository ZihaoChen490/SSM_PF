


from torch.optim.lr_scheduler import StepLR, OneCycleLR
from lightning import LightningModule
from pytorch_lightning.callbacks import Callback
from datautils import *
from utils import take_per_row
import numpy as np


class TransposeDataset(Dataset):
    def __init__(self, original_dataset):
        self.original_dataset = original_dataset

    def __len__(self):
        return len(self.original_dataset)

    def __getitem__(self, idx):
        sample = self.original_dataset[idx]
        # Assuming each sample is a tuple (data, label)
        # and you want to transpose the data part
        data, label = sample
        
        # Transpose the last two dimensions of the data tensor
        data = data.transpose(-1, -2)
        try:
            label = label.transpose(-1, -2)
        except:
            pass
        return data, label

class Trainer(LightningModule):
    def __init__(self, model,optimizer,lr_scheduler, cfg):
        super().__init__()
        self.save_hyperparameters(ignore=["model", "optimizer"])
        self.model = model
        self.optimizer = optimizer
        self.cfg = cfg
        self.train_acc_sum = []
        self.train_acc_len = []
        self.val_acc_sum = []
        self.val_acc_len = []
        self.lr_scheduler=lr_scheduler
        self.vqvae_pretraining =False
        self.vqvae_pretrain_steps = 500
        self.loss_log = []
        self.cum_loss = 0
        #print('hell cfg:',cfg)
        self.max_train_length = cfg['max_train_length']
        self.temporal_unit = 0


    def configure_optimizers(self):
        
        self.scheduler = {
            'scheduler': OneCycleLR(self.optimizer, max_lr=1e-2, steps_per_epoch=530, epochs=3000),#StepLR(self.optimizer,  step_size=30, gamma=0.1),
            'interval': 'step'
        }
        return [self.optimizer],[self.scheduler]
    
    def training_step(self, batch, batch_idx):
        x = batch[0] # Now the X is B,parirs[1,2],step_len,dim
        show=True if self.global_step % 200 == 0 and self.local_rank == 0 else False 
        current_lr = self.optimizer.param_groups[0]["lr"]
        self.log("lr", current_lr, prog_bar=True)
        
        print('x:',x.shape)
        #x,x2=X[:,0,:,:], X[:,1,:,:]
        if self.max_train_length is not None and x.size(1) > self.max_train_length:
            window_offset = np.random.randint(x.size(1) - self.max_train_length + 1)
            x = x[:, window_offset : window_offset + self.max_train_length]
        ts_l = x.size(1)
        crop_l = np.random.randint(low=2 ** (self.temporal_unit + 1), high=ts_l + 1)
        crop_left = np.random.randint(ts_l - crop_l + 1)
        crop_right = crop_left + crop_l
        crop_eleft = np.random.randint(crop_left + 1)
        crop_eright = np.random.randint(low=crop_right, high=ts_l + 1)
        crop_offset = np.random.randint(low=-crop_eleft, high=ts_l - crop_eright + 1, size=x.size(0))
        #print('X:',X.shape, 'y:',y.shape)
        x1=take_per_row(x, crop_offset + crop_eleft, crop_right - crop_eleft)
        x2=take_per_row(x, crop_offset + crop_left, crop_eright - crop_left)
        
        print('x1:',x1.shape, 'x2:',x2.shape)
        # Forward pass for the two augmented views
        # out1 = self._net()
        # out1 = out1[:, -crop_l:]
        # out2 = self._net(take_per_row(x, crop_offset + crop_left, crop_eright - crop_left))
        # out2 = out2[:, :crop_l]
        # Compute contrastive loss
        #loss = hierarchical_contrastive_loss(out1, out2,         temporal_unit=self.temporal_unit   )

        loss, linear_eval_loss, pred, decoder_loss = self.model(x1.transpose(0,2,1),x2.transpose(0,2,1), noise_ratio=10, label=y,show=show, logger=self.trainer.logger)
        self.log("diffusion_loss", loss, prog_bar=True)
        self.log("decoder_loss",decoder_loss, prog_bar=True)
        self.log("linear_eval_loss", linear_eval_loss, prog_bar=True)
        #acc = torch.nn.functional.mse_loss(pred, y, reduction='mean')
        print('pred:',pred.shape, 'y:',y.shape)
        acc = (pred.argmax(1) == y).float().sum()
        self.train_acc_sum.append(acc)
        self.train_acc_len.append(len(y))
        self.model.update_target_network(0.9996)
        # loss.backward()
        # self.optimizer.step()
        # self.lr_scheduler.step()ßß
        return loss +  linear_eval_loss + decoder_loss
    
   



        
       # return loss_log
    
    def on_train_epoch_end(self):
        # if self.vqvae_pretraining:
        #     return 
        acc = sum(self.train_acc_sum) / sum(self.train_acc_len)
        self.log("train_acc", acc, prog_bar=True)
        self.train_acc_sum = []
        self.train_acc_len = []


    def validation_step(self, batch, batch_idx):
        X, y = batch
        loss, linear_eval_loss, pred,_ = self.model(X, X, label=y,show=False, logger=self.trainer.logger)
        acc = (pred.argmax(1) == y).float().sum()
        
        #acc = torch.nn.functional.mse_loss(pred, y, reduction='mean')
        self.val_acc_sum.append(acc)
        self.val_acc_len.append(len(y))

    def on_validation_epoch_end(self):
        # if not self.vqvae_pretraining:
        acc = sum(self.val_acc_sum) / sum(self.val_acc_len)
        self.log("val_acc", acc, prog_bar=True)
        self.val_acc_sum = []
        self.val_acc_len = []



