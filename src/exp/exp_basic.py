import os
import torch
#from models import Autoformer, Transformer, TimesNet, Nonstationary_Transformer, DLinear, FEDformer, \
#    Informer, LightTS, Reformer, ETSformer, Pyraformer, PatchTST, MICN, Crossformer, FiLM, iTransformer, \
#    Koopa, TiDE, FreTS, TimeMixer, TSMixer, SegRNN, MambaSimple, TemporalFusionTransformer, SCINet, PAttn, TimeXer, \
#    WPMixer, MultiPatchFormer

# from src.arch.god_dynamight import god_dynamight
# from src.arch.exp_dynamight import ExpDynamight
class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        # print('Path:', Path.cwd())
        # self.save_dir = Path.cwd() / self.args.log_dir
        # print('Save dir:', self.save_dir)
        # self.model_dict = {
        #     'god_dynamight':god_dynamight,
        #     'exp_dynamight':ExpDynamight,
        # }
        # if args.model == 'Mamba':
        #     print('Please make sure you have successfully installed mamba_ssm')
        #     from models import Mamba
        #     self.model_dict['Mamba'] = Mamba

        # self.device = self._acquire_device()
        # self.model = self._build_model().to(self.device)
        self.args = args
        # self.device = self._acquire_device()
        try:
            self.model = self._build_model().to(args.rank)
        except:
            self.model = self._build_model().cuda()

    def _build_model(self):
        raise NotImplementedError
        return None

    # def _acquire_device(self):
    #     if self.args.device_config.use_gpu and self.args.device_config.gpu_type == 'cuda':
    #         devices = self.args.device_config.devices
    #         # os.environ["CUDA_VISIBLE_DEVICES"] = devices
    #         if self.args.device_config.use_multi_gpu:              
    #             local_rank = int(os.environ.get("LOCAL_RANK", 0))
    #             device = torch.device(f'cuda:{local_rank}')
    #         else:
    #             # os.environ["CUDA_VISIBLE_DEVICES"] = str(self.args.device_config.gpu)
    #             device = torch.device('cuda:{}'.format(self.args.device_config.gpu))
    #         print('Use GPU: {}'.format(device))
    #     elif self.args.device_config.use_gpu and self.args.device_config.gpu_type == 'mps':
    #         device = torch.device('mps')
    #         print('Use GPU: mps')
    #     else:
    #         device = torch.device('cpu')
    #         print('Use CPU')
    #     return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
