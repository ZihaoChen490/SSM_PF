import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.distributions.gumbel import Gumbel
from src.arch.layers.MCD import MCD
from src.utils.gumbel_softmax import gumbel_softmax



from src.arch.layers.SEBlock import SEBlock  # (mode="avg", K_IMP=K_total)

class TreeBlockDPAD(nn.Module):
    """
    One-class tree like D-PAD:
      - input series x: [B,N,T]
      - MCD at every node -> x_imf: [B,N,K,T]
      - mid/root: branch_select + gumbel_softmax -> 2 streams; reconstruct to [B,N,T] and recurse
      - leaf: return IMFs (or forecast if depth==1)
      - root: concat IMFs along K, forecast via per-IMF T->H->T + SE + sum + Linear(T->P)
    """
    def __init__(self, input_dim, input_len, total_level, current_level,
                 dropout, enc_hidden, output_len, K_IMP):
        super().__init__()
        self.N = input_dim         # channels
        self.T = input_len         # context length
        self.P = output_len        # prediction length
        self.K_IMP = K_IMP             # IMFs per decomp
        self.level = current_level
        self.total_level = total_level
        self.hidden = enc_hidden
        self.dropout = dropout

        # D-PAD: MCD at each node (use exact settings)
        self.MCD = MCD(K_IMP=K_IMP, kernel_size=(1,3), soft_max=False)

        # --- mid-level logic & child nodes ---
        if self.level != 0 and self.level != self.total_level:
            # middle node
            self.branch_select = nn.Sequential(
                nn.Linear(self.T, 64),
                nn.BatchNorm2d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
                nn.Linear(64, 2),
            )
            self.reconstruct_left = nn.Sequential(
                nn.Linear(self.T, self.hidden),
                nn.BatchNorm1d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden, self.T),
                nn.BatchNorm1d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
            )
            self.reconstruct_right = nn.Sequential(
                nn.Linear(self.T, self.hidden),
                nn.BatchNorm1d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden, self.T),
                nn.BatchNorm1d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
            )
            self.left  = TreeBlockDPAD(input_dim, input_len, total_level, current_level-1,
                                       dropout, enc_hidden, output_len, K_IMP)
            self.right = TreeBlockDPAD(input_dim, input_len, total_level, current_level-1,
                                       dropout, enc_hidden, output_len, K_IMP)

        # --- root logic (also has branch/reconstruct if total>0) ---
        if self.level == self.total_level:
            K_total = (2 ** self.total_level) * self.K_IMP
            self.activate = nn.LeakyReLU(inplace=True)
            # per-IMF forecast heads (ModuleList, like D-PAD)
            self.forecast_proj1 = nn.ModuleList([nn.Linear(self.T, self.hidden) for _ in range(K_total)])
            self.forecast_proj2 = nn.ModuleList([nn.Linear(self.hidden, self.T) for _ in range(K_total)])
            self.SE = SEBlock(mode="avg", K_IMP=K_total)
            self.forecast_fc = nn.Linear(self.T, self.P)

            if self.total_level != 0:
                self.branch_select = nn.Sequential(
                    nn.Linear(self.T, 64),
                    nn.BatchNorm2d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                    nn.Linear(64, 2),
                )
                self.reconstruct_left = nn.Sequential(
                    nn.Linear(self.T, self.hidden),
                    nn.BatchNorm1d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.hidden, self.T),
                    nn.BatchNorm1d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                )
                self.reconstruct_right = nn.Sequential(
                    nn.Linear(self.T, self.hidden),
                    nn.BatchNorm1d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.hidden, self.T),
                    nn.BatchNorm1d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                )
                self.left  = TreeBlockDPAD(input_dim, input_len, total_level, current_level-1,
                                           dropout, enc_hidden, output_len, K_IMP)
                self.right = TreeBlockDPAD(input_dim, input_len, total_level, current_level-1,
                                           dropout, enc_hidden, output_len, K_IMP)

    # ============== helpers ==============
    def decompose_MCD(self, x):                 # x: [B,N,T]
        return self.MCD(x)                      # -> [B,N,K,T]

    def reconstruct(self, x_imf):               # x_imf: [B,N,K,T]
        select_feature = self.branch_select(x_imf)  # (B, N, K, 2)
        # (B, N, K, 2) one_hot if hard = True
        hard_class = gumbel_softmax(select_feature, hard=False)

        x = x_imf.permute(0,1,3,2)              # [B,N,T,K]
        x_summed = torch.matmul(x, hard_class)      # [B,N,T,2]
        x_left  = self.reconstruct_left (x_summed[..., 0])  # [B,N,T]
        x_right = self.reconstruct_right(x_summed[..., 1])  # [B,N,T]
        return x_left, x_right

    def forecast(self, total_imf):

        for i in range(2**self.total_level*self.K_IMP):
            y_current_imf = self.forecast_proj2[i](
                self.activate(
                    self.forecast_proj1[i](total_imf[:, :, i, :])
                )
            )
            y_current_imf = y_current_imf.unsqueeze(2)
            if i == 0:
                y_imf = y_current_imf
            else:
                y_imf = torch.cat((y_imf, y_current_imf), axis=2)

        y_imf = self.SE(y_imf)  # (B, N, K, T) --> (B, N, K, T)
        y = torch.sum(y_imf, 2)  # (B, N, T)
        y = self.forecast_fc(y)
        # y = y.unsqueeze(2) # (B, N, T) -->  (B, N, 1, T)

        return y  # (B, N, 1, T)

    # ============== recursion ==============

    def forward(self, x):
        # returns the prediction when leaf-level
        if self.level == 0:
            x_imf = self.decompose_MCD(x)
            if 0 == self.total_level:  # only one level
                y = self.forecast(x_imf)
                return y
            else:
                return x_imf  # (B,N,K,T)
        else:
            x_imf = self.decompose_MCD(x)
            x_left, x_right = self.reconstruct(x_imf)
            imf_left = self.left(x_left)
            imf_right = self.right(x_right)
            # 2*(B,N,2^(level-1)*K,T) --> (B,N,2^level*K,T)
            total_imf = torch.cat([imf_left, imf_right], dim=2)

            if self.level == self.total_level:  # root-level
                y = self.forecast(total_imf)
                return y
            else:  # mid-level, only return, not predict。
                return total_imf


class TreeBlockDP(nn.Module):
    """
    One-class tree like D-PAD:
      - input series x: [B,N,T]
      - MCD at every node -> x_imf: [B,N,K,T]
      - mid/root: branch_select + gumbel_softmax -> 2 streams; reconstruct to [B,N,T] and recurse
      - leaf: return IMFs (or forecast if depth==1)
      - root: concat IMFs along K, forecast via per-IMF T->H->T + SE + sum + Linear(T->P)
    """
    def __init__(self, input_dim, input_len, total_level, current_level,
                 dropout, enc_hidden, output_len, K_IMP):
        super().__init__()
        self.N = input_dim         # channels
        self.T = input_len         # context length
        self.P = output_len        # prediction length
        self.K_IMP = K_IMP             # IMFs per decomp
        self.level = current_level
        self.total_level = total_level
        self.hidden = enc_hidden
        self.dropout = dropout

        # D-PAD: MCD at each node (use exact settings)
        self.MCD = MCD(K_IMP=K_IMP, kernel_size=(1,3), soft_max=False)

        # --- mid-level logic & child nodes ---
        if self.level != 0 and self.level != self.total_level:
            # middle node
            self.branch_select = nn.Sequential(
                nn.Linear(self.T, 64),
                nn.BatchNorm2d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
                nn.Linear(64, 2),
            )
            self.reconstruct_left = nn.Sequential(
                nn.Linear(self.T, self.hidden),
                nn.BatchNorm1d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden, self.T),
                nn.BatchNorm1d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
            )
            self.reconstruct_right = nn.Sequential(
                nn.Linear(self.T, self.hidden),
                nn.BatchNorm1d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden, self.T),
                nn.BatchNorm1d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
            )
            self.left  = TreeBlockDP(input_dim, input_len, total_level, current_level-1,
                                       dropout, enc_hidden, output_len, K_IMP)
            self.right = TreeBlockDP(input_dim, input_len, total_level, current_level-1,
                                       dropout, enc_hidden, output_len, K_IMP)

        # --- root logic (also has branch/reconstruct if total>0) ---
        if self.level == self.total_level:
            K_total = (2 ** self.total_level) * self.K_IMP
            self.activate = nn.LeakyReLU(inplace=True)
            # per-IMF forecast heads (ModuleList, like D-PAD)
            self.forecast_proj1 = nn.ModuleList([nn.Linear(self.T, self.hidden) for _ in range(K_total)])
            self.forecast_proj2 = nn.ModuleList([nn.Linear(self.hidden, self.T) for _ in range(K_total)])
            self.SE = SEBlock(mode="avg", K_IMP=K_total)
            self.forecast_fc = nn.Linear(self.T, self.P)

            if self.total_level != 0:
                self.branch_select = nn.Sequential(
                    nn.Linear(self.T, 64),
                    nn.BatchNorm2d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                    nn.Linear(64, 2),
                )
                self.reconstruct_left = nn.Sequential(
                    nn.Linear(self.T, self.hidden),
                    nn.BatchNorm1d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.hidden, self.T),
                    nn.BatchNorm1d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                )
                self.reconstruct_right = nn.Sequential(
                    nn.Linear(self.T, self.hidden),
                    nn.BatchNorm1d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.hidden, self.T),
                    nn.BatchNorm1d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                )
                self.left  = TreeBlockDPAD(input_dim, input_len, total_level, current_level-1,
                                           dropout, enc_hidden, output_len, K_IMP)
                self.right = TreeBlockDPAD(input_dim, input_len, total_level, current_level-1,
                                           dropout, enc_hidden, output_len, K_IMP)

    # ============== helpers ==============
    def decompose_MCD(self, x):                 # x: [B,N,T]
        return self.MCD(x)                      # -> [B,N,K,T]

    def reconstruct(self, x_imf):               # x_imf: [B,N,K,T]
        select_feature = self.branch_select(x_imf)  # (B, N, K, 2)
        # (B, N, K, 2) one_hot if hard = True
        hard_class = gumbel_softmax(select_feature, hard=False)

        x = x_imf.permute(0,1,3,2)              # [B,N,T,K]
        x_summed = torch.matmul(x, hard_class)      # [B,N,T,2]
        x_left  = self.reconstruct_left (x_summed[..., 0])  # [B,N,T]
        x_right = self.reconstruct_right(x_summed[..., 1])  # [B,N,T]
        return x_left, x_right

    def forecast(self, total_imf):

        for i in range(2**self.total_level*self.K_IMP):
            y_current_imf = self.forecast_proj2[i](
                self.activate(
                    self.forecast_proj1[i](total_imf[:, :, i, :])
                )
            )
            y_current_imf = y_current_imf.unsqueeze(2)
            if i == 0:
                y_imf = y_current_imf
            else:
                y_imf = torch.cat((y_imf, y_current_imf), axis=2)

        y_imf = self.SE(y_imf)  # (B, N, K, T) --> (B, N, K, T)
        y = torch.sum(y_imf, 2)  # (B, N, T)
        y = self.forecast_fc(y)
        # y = y.unsqueeze(2) # (B, N, T) -->  (B, N, 1, T)

        return y  # (B, N, 1, T)

    # ============== recursion ==============

    def forward(self, x):
        # returns the prediction when leaf-level
        if self.level == 0:
            x_imf = self.decompose_MCD(x)
            if 0 == self.total_level:  # only one level
                y = self.forecast(x_imf)
                return y
            else:
                return x_imf  # (B,N,K,T)
        else:
            x_imf = self.decompose_MCD(x)
            x_left, x_right = self.reconstruct(x_imf)
            imf_left = self.left(x_left)
            imf_right = self.right(x_right)
            # 2*(B,N,2^(level-1)*K,T) --> (B,N,2^level*K,T)
            total_imf = torch.cat([imf_left, imf_right], dim=2)

            if self.level == self.total_level:  # root-level
                y = self.forecast(total_imf)
                return y
            else:  # mid-level, only return, not predict。
                return total_imf

class TreeBlockDP(nn.Module):
    """
    One-class tree like D-PAD:
      - input series x: [B,N,T]
      - MCD at every node -> x_imf: [B,N,K,T]
      - mid/root: router (gumbel) with optional DP stick-breaking prior over IMFs
      - leaf: return IMFs (or forecast if depth==1)
      - root: concat IMFs along K, forecast via per-IMF T->H->T + SE + sum + Linear(T->P)
    """
    def __init__(
        self,
        input_dim, input_len, total_level, current_level,
        dropout, enc_hidden, output_len, K_IMP,
        use_dp_router: bool = True,     # NEW: enable DP Mixture on routing
        dp_hidden: int = 128            # NEW: tiny MLP size for DP heads
    ):
        super().__init__()
        self.N = input_dim         # channels
        self.T = input_len         # context length
        self.P = output_len        # prediction length
        self.K_IMP = K_IMP         # IMFs per decomp
        self.level = current_level
        self.total_level = total_level
        self.hidden = enc_hidden
        self.dropout = dropout
        self.use_dp_router = use_dp_router
        self.dp_hidden = dp_hidden

        # D-PAD: MCD at each node
        self.MCD = MCD(K_IMP=K_IMP, kernel_size=(1, 3), soft_max=False)

        # --- mid-level logic & child nodes ---
        if self.level != 0 and self.level != self.total_level:
            # router producing 2-way logits per IMF (last dim = 2)
            self.branch_select = nn.Sequential(
                nn.Linear(self.T, 64),
                nn.BatchNorm2d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
                nn.Linear(64, 2),
            )
            # light recon projectors back to [B,N,T]
            self.reconstruct_left = nn.Sequential(
                nn.Linear(self.T, self.hidden),
                nn.BatchNorm1d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden, self.T),
                nn.BatchNorm1d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
            )
            self.reconstruct_right = nn.Sequential(
                nn.Linear(self.T, self.hidden),
                nn.BatchNorm1d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden, self.T),
                nn.BatchNorm1d(self.N, affine=False),
                nn.LeakyReLU(inplace=True),
            )

            # children
            self.left  = TreeBlockDP(
                input_dim, input_len, total_level, current_level - 1,
                dropout, enc_hidden, output_len, K_IMP,
                use_dp_router=use_dp_router, dp_hidden=dp_hidden
            )
            self.right = TreeBlockDP(
                input_dim, input_len, total_level, current_level - 1,
                dropout, enc_hidden, output_len, K_IMP,
                use_dp_router=use_dp_router, dp_hidden=dp_hidden
            )

        # --- root logic (also has branch/reconstruct if total>0) ---
        if self.level == self.total_level:
            K_total = (2 ** self.total_level) * self.K_IMP
            self.activate = nn.LeakyReLU(inplace=True)
            # per-IMF forecast heads
            self.forecast_proj1 = nn.ModuleList([nn.Linear(self.T, self.hidden) for _ in range(K_total)])
            self.forecast_proj2 = nn.ModuleList([nn.Linear(self.hidden, self.T) for _ in range(K_total)])
            self.SE = SEBlock(mode="avg", K_IMP=K_total)
            self.forecast_fc = nn.Linear(self.T, self.P)

            if self.total_level != 0:
                self.branch_select = nn.Sequential(
                    nn.Linear(self.T, 64),
                    nn.BatchNorm2d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                    nn.Linear(64, 2),
                )
                self.reconstruct_left = nn.Sequential(
                    nn.Linear(self.T, self.hidden),
                    nn.BatchNorm1d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.hidden, self.T),
                    nn.BatchNorm1d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                )
                self.reconstruct_right = nn.Sequential(
                    nn.Linear(self.T, self.hidden),
                    nn.BatchNorm1d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.hidden, self.T),
                    nn.BatchNorm1d(self.N, affine=False),
                    nn.LeakyReLU(inplace=True),
                )
                # FIX: instantiate this class (was TreeBlockDPAD)
                self.left  = TreeBlockDP(
                    input_dim, input_len, total_level, current_level - 1,
                    dropout, enc_hidden, output_len, K_IMP,
                    use_dp_router=use_dp_router, dp_hidden=dp_hidden
                )
                self.right = TreeBlockDP(
                    input_dim, input_len, total_level, current_level - 1,
                    dropout, enc_hidden, output_len, K_IMP,
                    use_dp_router=use_dp_router, dp_hidden=dp_hidden
                )

        # --- lightweight DP heads (only on nodes that reconstruct) ---
        if self.level != 0:  # root & mids use reconstruct()
            if self.use_dp_router:
                # per-channel 1x1 conv to keep channels separate, summarize over time
                self.dp_feat = nn.Conv2d(self.N, self.N, kernel_size=1, groups=self.N, bias=True)
                # tiny MLPs to predict (a,b) for Kumaraswamy over K
                self.dp_a_head = nn.Sequential(
                    nn.Linear(self.K_IMP, self.dp_hidden), nn.GELU(), nn.Linear(self.dp_hidden, self.K_IMP)
                )
                self.dp_b_head = nn.Sequential(
                    nn.Linear(self.K_IMP, self.dp_hidden), nn.GELU(), nn.Linear(self.dp_hidden, self.K_IMP)
                )

    # ============== helpers ==============
    def decompose_MCD(self, x):                 # x: [B,N,T]
        return self.MCD(x)                      # -> [B,N,K,T]

    def _dp_weights(self, x_imf):               # x_imf: [B,N,K,T] -> π: [B,N,K]
        # summarize over time
        s = self.dp_feat(x_imf).mean(dim=-1)                         # [B,N,K]
        a = F.softplus(self.dp_a_head(s.view(s.size(0)*s.size(1), s.size(2)))).view_as(s) + 1e-3
        b = F.softplus(self.dp_b_head(s.view(s.size(0)*s.size(1), s.size(2)))).view_as(s) + 1e-3
        if self.training:
            u = torch.rand_like(a)
            v = (1 - u.pow(1.0 / b)).pow(1.0 / a)                    # [B,N,K]
        else:
            v = a / (a + b + 1e-8)
        one_minus_v = 1 - v
        cumprod = torch.cumprod(one_minus_v, dim=-1)                 # [B,N,K]
        pad = torch.ones_like(v[..., :1])
        denom = torch.cat([pad, cumprod[..., :-1]], dim=-1)          # [B,N,K]
        pi = v * denom                                               # [B,N,K]
        return pi / (pi.sum(dim=-1, keepdim=True) + 1e-8)

    def reconstruct(self, x_imf):               # x_imf: [B,N,K,T]
        """
        Router: combine DP stick-breaking weights π (over IMFs) with
        gumbel/softmax left-right probs per IMF, then aggregate IMFs
        into two streams and project back to [B,N,T].
        """
        # logits for left/right per IMF
        logits = self.branch_select(x_imf)                           # [B,N,K,2]

        if self.use_dp_router:
            # DP stick-breaking over K (per channel)
            pi = self._dp_weights(x_imf)                             # [B,N,K]
            # left prob per IMF from logits
            qL = F.softmax(logits, dim=-1)[..., 0]                   # [B,N,K]
            # combine: IMF weights for left/right
            wL = (pi * qL).unsqueeze(-1)                             # [B,N,K,1]
            wR = (pi * (1 - qL)).unsqueeze(-1)                       # [B,N,K,1]
            # aggregate along K
            x = x_imf.permute(0, 1, 3, 2)                            # [B,N,T,K]
            x_summed_L = (x * wL).sum(-1)                            # [B,N,T]
            x_summed_R = (x * wR).sum(-1)                            # [B,N,T]
        else:
            # original gumbel router (soft)
            hard_class = F.gumbel_softmax(logits, hard=False)        # [B,N,K,2]
            x = x_imf.permute(0, 1, 3, 2)                            # [B,N,T,K]
            x_summed = torch.matmul(x, hard_class)                   # [B,N,T,2]
            x_summed_L = x_summed[..., 0]                            # [B,N,T]
            x_summed_R = x_summed[..., 1]                            # [B,N,T]

        # light reconstruction to [B,N,T]
        x_left  = self.reconstruct_left (x_summed_L)                 # [B,N,T]
        x_right = self.reconstruct_right(x_summed_R)                 # [B,N,T]
        return x_left, x_right

    def forecast(self, total_imf):                                   # total_imf: [B,N,K_total,T]
        # per-IMF 2-layer head, SE, sum, then Linear(T->P)
        K_total = (2 ** self.total_level) * self.K_IMP
        y_imf = None
        for i in range(K_total):
            y_curr = self.forecast_proj2[i](
                self.activate(self.forecast_proj1[i](total_imf[:, :, i, :]))
            ).unsqueeze(2)                                           # [B,N,1,T]
            y_imf = y_curr if y_imf is None else torch.cat([y_imf, y_curr], dim=2)

        y_imf = self.SE(y_imf)                                       # [B,N,K_total,T]
        y = torch.sum(y_imf, dim=2)                                  # [B,N,T]
        y = self.forecast_fc(y)                                      # [B,N,P]
        return y

    # ============== recursion ==============
    def forward(self, x):                                            # x: [B,T,N]
        # returns the prediction when leaf-level
        if self.level == 0:
            x_imf = self.decompose_MCD(x)                            # [B,N,K,T]
            if self.total_level == 0:                                # single level
                return self.forecast(x_imf)
            else:
                return x_imf
        else:
            x_imf = self.decompose_MCD(x)                            # [B,N,K,T]
            x_left, x_right = self.reconstruct(x_imf)                # [B,N,T], [B,N,T]
            imf_left = self.left(x_left)                             # [B,N,*,T] or IMFs
            imf_right = self.right(x_right)
            total_imf = torch.cat([imf_left, imf_right], dim=2)      # [B,N,2^l*K,T]
            if self.level == self.total_level:                       # root-level
                return self.forecast(total_imf)
            else:
                return total_imf

class DPAD(nn.Module):
    def __init__(self, input_dim, input_len, num_levels, dropout, enc_hidden, dec_hidden, output_len, K_IMP):
        super().__init__()
        self.levels = num_levels
        self.TreeBlock = TreeBlockDPAD(
            input_dim=input_dim,
            input_len=input_len,
            total_level=num_levels-1,
            current_level=num_levels-1,
            dropout=dropout,
            enc_hidden=enc_hidden,
            output_len=output_len,
            K_IMP=K_IMP
        )

    def forward(self, x):

        x = self.TreeBlock(x)  # (B, N, 2^level-1, T)

        return x
    
class DPADIMFTree(nn.Module):
    def __init__(self, output_len, input_len, input_dim=9, enc_hidden=1, dec_hidden=1, num_levels=3, dropout=0.5,
                 single_step_output_One=0, K_IMP=6, RIN=0):
        super(DPADIMFTree, self).__init__()

        self.input_dim = input_dim
        self.input_len = input_len
        self.output_len = output_len
        self.enc_hidden = enc_hidden
        self.dec_hidden = dec_hidden
        self.num_levels = num_levels
        self.single_step_output_One = single_step_output_One
        self.dropout = dropout
        self.K_IMP = K_IMP
        self.RIN = RIN

        self.DPAD = DPAD(
            input_dim=self.input_dim,
            input_len=self.input_len,
            num_levels=self.num_levels,
            dropout=self.dropout,
            enc_hidden=self.enc_hidden,
            dec_hidden=self.dec_hidden,
            output_len=output_len,
            K_IMP=self.K_IMP
        )

        ### RIN Parameters ###
        if self.RIN:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, input_dim))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, input_dim))

    def forward(self, x):

        ### activated when RIN flag is set ###
        if self.RIN:
            means = x.mean(1, keepdim=True).detach()
            x = x - means
            stdev = torch.sqrt(
                torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x /= stdev
            x = x * self.affine_weight + self.affine_bias

        x = x.permute(0, 2, 1)  # (B,N,T)
        x = self.DPAD(x)
        x = x.permute(0, 2, 1)   # (B,T,N)

        if self.RIN:
            x = x - self.affine_bias
            x = x / (self.affine_weight + 1e-10)
            x = x * stdev
            x = x + means

        return x

class DPStickBreakerGate(nn.Module):
    """
    Produces mixture weights π over IMF axis (K) using a Kumaraswamy
    stick-breaking parameterization. Input feature is an IMF summary.
    """
    def __init__(self, N, K, hidden=128):
        super().__init__()
        self.N, self.K = N, K
        self.feat = nn.Sequential(
            nn.Conv2d(N, N, kernel_size=1, groups=N),  # per-channel
            nn.GELU(),
        )
        self.a_head = nn.Sequential(nn.Linear(K, hidden), nn.GELU(), nn.Linear(hidden, K))
        self.b_head = nn.Sequential(nn.Linear(K, hidden), nn.GELU(), nn.Linear(hidden, K))

    def forward(self, imfs_ctx):  # imfs_ctx: [B,N,K,T] (context IMFs at root)
        # summarize over time to get per-IMF energy
        B, N, K, T = imfs_ctx.shape
        s = self.feat(imfs_ctx).mean(dim=-1)         # [B,N,K]
        a = F.softplus(self.a_head(s.view(B*N, K))).view(B,N,K)
        b = F.softplus(self.b_head(s.view(B*N, K))).view(B,N,K)

        # sample v ~ Kumar(a,b) (training); at eval you can use mean E[v]≈a/(a+b)
        if self.training:
            u = torch.rand_like(a)
            v = (1 - u.pow(1.0 / b)).pow(1.0 / a)    # [B,N,K]
        else:
            v = a / (a + b + 1e-8)

        one_minus_v = 1 - v
        cumprod = torch.cumprod(one_minus_v, dim=-1)             # [B,N,K]
        pad = torch.ones(B, N, 1, device=v.device, dtype=v.dtype)
        denom = torch.cat([pad, cumprod[..., :-1]], dim=-1)      # [B,N,K]
        pi = v * denom                                           # [B,N,K]
        pi = pi / (pi.sum(dim=-1, keepdim=True) + 1e-8)
        return pi, {'dp_a': a, 'dp_b': b}



class ARLeaf(nn.Module):
    """
    Depthwise AR(k) with shared weights over (N,K). Predicts P steps by
    iterative rollout. Input: IMFs [B,N,K,T] -> Output: [B,N,K,P]
    """
    def __init__(self, N, K, order=7, dropout=0.0):
        super().__init__()
        self.N, self.K, self.order = N, K, order
        C = N*K
        self.filter = nn.Conv1d(C, C, kernel_size=order, groups=C, bias=True)
        self.do = nn.Dropout(dropout)

    @torch.no_grad()
    def _gather_tail(self, buf, need):
        # return last `need` steps from buf along time
        return buf[..., -need:]

    def forward(self, imfs, P: int):  # imfs: [B,N,K,T]
        B, N, K, T = imfs.shape
        C = N*K
        y = imfs.view(B, C, T)                 # [B,C,T]
        k = self.order
        preds = []
        # iterative AR rollout
        for _ in range(P):
            if y.size(-1) < k:
                pad = y[..., :1].repeat(1,1,k - y.size(-1))
                ctx = torch.cat([pad, y], dim=-1)
            else:
                ctx = y[..., -k:]
            step = self.filter(ctx)[:, :, -1]  # [B,C] from last position
            step = self.do(step)
            step = step.unsqueeze(-1)          # [B,C,1]
            y = torch.cat([y, step], dim=-1)
            preds.append(step)
        yP = torch.cat(preds, dim=-1).view(B, N, K, P)  # [B,N,K,P]
        return yP

class FFLeaf(nn.Module):
    """Map IMFs [B,N,K,T] → [B,N,K,P] in one shot (like D-PAD’s forecast head)."""
    def __init__(self, N, K, T, P, hidden=128, dropout=0.1):
        super().__init__()
        C = N*K
        self.net = nn.Sequential(
            nn.LayerNorm((C, T)),
            nn.Dropout(dropout),
        )
        # per-(N,K) Linear(T→P) via grouped 1×1 Conv over time
        self.proj = nn.Conv1d(C, C, kernel_size=1, bias=True)  # keep channels
        self.fc   = nn.Linear(T, P)  # shared across channels; matches D-PAD spirit

    def forward(self, imfs):  # [B,N,K,T]
        B,N,K,T = imfs.shape
        y = imfs.view(B, N*K, T)         # [B,C,T]
        y = self.net(y)
        y = self.proj(y)                 # [B,C,T]
        y = self.fc(y)                   # [B,C,P]
        return y.view(B, N, K, -1)       # [B,N,K,P]


class Router(nn.Module):
    """Soft left/right split over K via Gumbel-sigmoid; reconstruct 2 streams."""
    def __init__(self, N, K, hidden=128, tau=1.0, dropout=0.1):
        super().__init__()
        self.tau = tau
        self.score = nn.Sequential(
            nn.Conv2d(N, N, kernel_size=1, groups=N), nn.LeakyReLU(), nn.Dropout(dropout)
        )
        self.recon_L = nn.Sequential(nn.Linear(K, hidden), nn.LeakyReLU(), nn.Linear(hidden, 1))
        self.recon_R = nn.Sequential(nn.Linear(K, hidden), nn.LeakyReLU(), nn.Linear(hidden, 1))

    def forward(self, imfs):          # [B,N,K,T]
        B,N,K,T = imfs.shape
        s = self.score(imfs).mean(-1)         # [B,N,K]
        g = Gumbel(0.0, 1.0).sample(s.shape).to(s.device)
        m = torch.sigmoid((s + g) / self.tau) # [B,N,K], soft mask for left

        # make two aggregated series [B,N,T] by weighting IMFs along K with learned projections
        wL = self.recon_L(m.view(B*N, K)).view(B,N,1)  # [B,N,1]
        wR = self.recon_R((1-m).view(B*N, K)).view(B,N,1)
        xL = (imfs * m.unsqueeze(-1)).sum(2) * wL      # [B,N,T]
        xR = (imfs * (1-m).unsqueeze(-1)).sum(2) * wR  # [B,N,T]
        return xL, xR, m


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--window_size', type=int, default=96)
    parser.add_argument('--horizon', type=int, default=96)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--hidden-size', default=512,
                        type=int, help='hidden size of module')
    parser.add_argument('--depth', default=2, type=int, help='Tree depth')
    parser.add_argument('--K_IMF', default=6, type=int, help='Number of IMFs')
    args = parser.parse_args()
    
    model = DPADIMFTree(
        input_dim=8,
        latent_dim=args.hidden_size,
        pred_len=args.horizon,
        K_IMF=args.K_IMF,
        depth=args.depth,
        dropout=args.dropout
    ).cuda()
    
    x = torch.randn(32, 168, 8).cuda()
    latent, pred, y_imf, series = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Latent shape: {latent.shape}")
    print(f"Prediction shape: {pred.shape}")
    print(f"IMF shape: {y_imf.shape}")
    print(f"Series shape: {series.shape}")