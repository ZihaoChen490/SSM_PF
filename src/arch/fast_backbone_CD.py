import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def _gauss1d_kernel(sigma: float, device, dtype):
    radius = int(3 * sigma) + 1
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(x**2) / (2 * sigma * sigma))
    k = k / k.sum()
    return k.view(1, 1, -1)  # [1,1,K]

@torch.no_grad()
def imf_scale_space_DoG(x, K=6, sig0=1.0, ratio=1.6):
    """
    x: [B*, C, L] → returns imfs: [B*, C, K, L] (K-1 DoG bands + 1 coarse residual)
    """
    Bc, C, L = x.shape
    sigmas = [sig0 * (ratio ** i) for i in range(K)]
    smooth = []
    for s in sigmas:
        k = _gauss1d_kernel(s, x.device, x.dtype)
        y = F.conv1d(x, k.expand(C, 1, -1), padding=k.size(-1)//2, groups=C)
        smooth.append(y)
    imfs = []
    for i in range(K - 1):
        imfs.append(smooth[i] - smooth[i + 1])  # DoG band
    imfs.append(smooth[-1])                      # coarse residual
    return torch.stack(imfs, dim=2)              # [B*, C, K, L]


@torch.no_grad()
def energy_gate_select(imfs, win=32, temperature=1.0):
    """
    imfs: [B*, C, K, L] → gate: [B*, K, L], mixed: [B*, C, L]
    """
    Bc, C, K, L = imfs.shape
    win = int(min(win, L))
    if win < 1:  # degenerate
        gate = torch.full((Bc, K, L), 1.0 / K, device=imfs.device, dtype=imfs.dtype)
        mixed = (imfs * gate.unsqueeze(1)).sum(dim=2)
        return mixed, gate

    # sum over channels → [B*, K, L]
    power = (imfs**2).sum(dim=1)

    # SAME-length pooling: pad = (k-1)//2 (works for odd/even k)
    pad = (win - 1) // 2
    en = F.avg_pool1d(power, kernel_size=win, stride=1, padding=pad)  # [B*, K, L] if formula holds

    # just in case (rare off-by-one on tiny L): center-crop/trim to L
    if en.size(-1) != L:
        if en.size(-1) > L:
            off = (en.size(-1) - L) // 2
            en = en[..., off:off+L]
        else:
            # pad to the right
            en = F.pad(en, (0, L - en.size(-1)))

    gate = torch.softmax(en / max(1e-6, temperature), dim=1)           # [B*, K, L]
    mixed = (imfs * gate.unsqueeze(1)).sum(dim=2)                      # [B*, C, L]
    return mixed, gate

@torch.no_grad()
def split_components_2way(imfs, win=32, temperature=1.0, mode="lowhigh"):
    """
    imfs: [B*, C, K, L]
    returns: x_left, x_right  (both [B*, C, L])
    """
    Bc, C, K, L = imfs.shape
    win = int(min(win, L))
    power = (imfs**2).sum(dim=1)  # [B*, K, L]

    pad = (win - 1)//2
    en = F.avg_pool1d(power, kernel_size=win, stride=1, padding=pad)  # [B*, K, L]
    if en.size(-1) != L:  # very small-L guard
        en = en[..., :L] if en.size(-1) > L else F.pad(en, (0, L - en.size(-1)))

    gateK = torch.softmax(en / max(1e-6, temperature), dim=1)  # [B*, K, L]

    if mode == "lowhigh":
        # left: low bands, right: high bands (smooth split ok too)
        k = torch.arange(K, device=imfs.device)
        mL = (k < (K//2)).float().view(1, K, 1)
        mR = 1.0 - mL
    elif mode == "top1_rest":
        idx = gateK.argmax(dim=1)                         # [B*, L]
        mL = F.one_hot(idx, num_classes=K).permute(0,2,1).float()  # [B*, K, L]
        mR = 1.0 - mL
    else:
        raise ValueError("mode must be 'lowhigh' or 'top1_rest'")

    gL = gateK * mL; sL = gL.sum(dim=1, keepdim=True).clamp_min(1e-8); gL = gL / sL
    gR = gateK * mR; sR = gR.sum(dim=1, keepdim=True).clamp_min(1e-8); gR = gR / sR

    x_left  = (imfs * gL.unsqueeze(1)).sum(dim=2)   # [B*, C, L]
    x_right = (imfs * gR.unsqueeze(1)).sum(dim=2)   # [B*, C, L]
    return x_left, x_right

class ChannelLeafIMF(nn.Module):
    """
    Leaf = (optional light conv) + no-grad Gaussian DoG IMFs + energy gate + reconstruct.
    Keeps I/O shape: x: [B*, Ch, L] -> y: [B*, Ch, L]
    """
    def __init__(self, ch, base_leaf_factory=None, K=6, sig0=1.0, ratio=1.6, win=32, temperature=1.0):
        super().__init__()
        self.base = base_leaf_factory(ch) if base_leaf_factory is not None else nn.Identity()
        self.K, self.sig0, self.ratio = K, sig0, ratio
        self.win, self.temperature = win, temperature

    def forward(self, x):  # [B*, Ch, L]
        # optional tiny per-channel leaf op (your TreeConvLeaf)
        x_base = self.base(x)

        # no-grad multi-band decomposition
        with torch.no_grad():
            imfs = imf_scale_space_DoG(x_base, K=self.K, sig0=self.sig0, ratio=self.ratio)   # [B*,Ch,K,L]
            mixed, gate = energy_gate_select(imfs, win=self.win, temperature=self.temperature)

        # residual skip to keep capacity (purely deterministic)
        return mixed  # you can also return (mixed, gate) if you want to inspect


class ChannelTree(nn.Module):
    def __init__(self, ch, depth, leaf_factory, kernel_size=5, dropout=0.0, causal=False,
                 K_imf=6, sig0=1.0, ratio=1.6, win=32, temperature=1.0):
        super().__init__()
        self.depth = depth
        self.ch = ch
        self.causal = causal
        self.K = K_imf
        self.sig0 = sig0
        self.ratio = ratio
        self.win = win
        self.temperature = temperature

        if depth == 0:
            # base per-channel conv leaf (cheap)
            def base_leaf_factory(ch_): 
                return leaf_factory(ch_)
            # wrap with no-grad IMF decomposition + selection
            self.leaf = ChannelLeafIMF(
                ch, base_leaf_factory=base_leaf_factory,
                K=K_imf, sig0=sig0, ratio=ratio, win=win, temperature=temperature
            )
            self.left = self.right = None
        else:
            chL = ch // 2
            chR = ch - chL
            self.left  = ChannelTree(chL, depth-1, leaf_factory, kernel_size, dropout, causal,
                                     K_imf, sig0, ratio, win, temperature)
            self.right = ChannelTree(chR, depth-1, leaf_factory, kernel_size, dropout, causal,
                                     K_imf, sig0, ratio, win, temperature)
            self.mix = nn.Identity()

    def forward(self, x):  # [B*, C, L]
        if self.depth == 0:
            return self.leaf(x)
        chL = self.left.ch
        xL, xR = torch.split(x, [chL, self.ch - chL], dim=1)
        # decompose & 2-way reconstruct at THIS level (DPAD-style)
        # with torch.no_grad():
        #     imfs = imf_scale_space_DoG(x, K=self.K, sig0=self.sig0, ratio=self.ratio)  # [B*,C,K,L]
        #     xL, xR = split_components_2way(imfs, win=self.win, temperature=self.temperature, mode="lowhigh")
        with torch.no_grad():
            xL, xR = exchange_imfs_lowhigh(xL, xR, K=self.K, sig0=self.sig0, ratio=self.ratio)
        yL = self.left(xL)
        yR = self.right(xR)
        y  = torch.cat([yL, yR], dim=1)

        return self.mix(y)

@torch.no_grad()
def exchange_imfs_lowhigh(xL, xR, K=6, sig0=1.0, ratio=1.6):
    """
    xL,xR: [B*, C_L|C_R, L]  → return xL_mix, xR_mix after exchanging bands.
    Low bands (0..mid-1) kept from self; high bands (mid..K-1) taken from the other side.
    """
    imfL = imf_scale_space_DoG(xL, K=K, sig0=sig0, ratio=ratio)  # [B*, C_L, K, L]
    imfR = imf_scale_space_DoG(xR, K=K, sig0=sig0, ratio=ratio)  # [B*, C_R, K, L]
    mid = K // 2
    # left keeps its lows, gets right's highs
    xL_mix = imfL[:, :, :mid].sum(dim=2) + imfR[:, :, mid:].sum(dim=2)   # [B*, C_L, L]
    # right keeps its lows, gets left's highs
    xR_mix = imfR[:, :, :mid].sum(dim=2) + imfL[:, :, mid:].sum(dim=2)   # [B*, C_R, L]
    return xL_mix, xR_mix

def _same_pad_1d(k, d=1):
    return (k - 1) * d // 2
class TreeConvLeaf(nn.Module):
    """
    Lightweight leaf (per-channel depthwise conv + GLU + norm + residual).
    No FiLM / time embedding — by design (we're paring it back).
    Input/Output: x [B*, Ch, L]
    """
    def __init__(self, ch, kernel_size=5, dilation=1, dropout=0.0, causal=False):
        super().__init__()
        self.causal = causal
        self.dilation = dilation
        self.dw = nn.Conv1d(ch, ch, kernel_size,
                            padding=0 if causal else _same_pad_1d( kernel_size, dilation),
                            dilation=dilation, groups=ch)
        self.pw_in  = nn.Conv1d(ch, 2*ch, 1)
        self.pw_out = nn.Conv1d(ch, ch, 1)
        self.norm   = nn.LayerNorm(ch)
        self.drop   = nn.Dropout(dropout)

    def forward(self, x):               # x: [B*, Ch, L]
        if self.causal:
            pad = (self.dw.kernel_size[0]-1) * self.dilation
            h = self.dw(F.pad(x, (pad, 0)))
        else:
            h = self.dw(x)
        h = self.pw_in(h)
        h_g, h_x = h.chunk(2, dim=1)
        h = torch.sigmoid(h_g) * h_x     # GLU
        h = self.pw_out(h)
        h = h.transpose(1, 2)            # [B*, L, Ch]
        h = self.norm(h).transpose(1, 2)
        h = self.drop(h)
        return x + h                      # residual


class FastBackbone(nn.Module):
    def __init__(self,
                 input_dim,
                 hidden_dim,
                 output_dim,
                 step_emb,
                 num_residual_blocks,
                 num_features,
                 residual_block="dwglu",
                 dropout=0.0,
                 init_skip=True,
                 kernel_size=5,
                 causal=True,
                 use_tree=True, 
                 leaf_kernel=7,    # NEW
                 overlap=8,
                 tree_depth=None):            # NEW
        super().__init__()
        self.init_skip = init_skip
        self.hidden_dim = hidden_dim
        self.num_features = num_features
        self.K = leaf_kernel

        # keep your channel-separable "fanout" init
        self.cs_init = nn.Conv1d(
            in_channels=input_dim,
            out_channels=input_dim * hidden_dim,
            kernel_size=1,
            groups=input_dim,
            bias=True
        )

        # (We’re deliberately **not** using time/FiLM here)
        self.feat_proj = None

        # ====== TREE instead of ModuleList ======
        self.use_tree = use_tree
        # choose a depth that divides channels nicely
        if tree_depth is None:
            # max depth so that each leaf has >= 8 channels (tweak threshold if you like)
            max_depth = int(math.floor(math.log2(hidden_dim)))
            depth = max(0, min(max_depth, 3))  # cap depth to avoid tiny leaves; tweak freely
        else:
            depth = int(tree_depth)

        def leaf_factory(ch):
            return TreeConvLeaf(ch, kernel_size=kernel_size, dilation=1, dropout=dropout, causal=causal)
        self.tree = ChannelTree(ch=input_dim * hidden_dim, depth=depth, leaf_factory=leaf_factory, K_imf=self.K, sig0=1.0, ratio=1.6, win=8, temperature=1.0)

        # head (unchanged)
        self.out_linear = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, input, t=None, features=None):
        """
        input: [B,L,C]
        output: [B,L,C]  (same as your current backbone)
        """
        B, L, C = input.shape
        # (optional) side features — keep simple sum-in; no FiLM
        # if features is not None and self.num_features and self.num_features > 0:
        #     if self.feat_proj is None:
        #         self.feat_proj = nn.Linear(features.size(-1), self.hidden_dim).to(features.device)
        #     f_h = self.feat_proj(features)     # [B,L,H]
        #     x0 = input + f_h
        # else:
        #     x0 = input
        # channel-separable expand to [B*C, H, L]
        x = input.transpose(1, 2).contiguous()    # [B, C, L]
        x = self.cs_init(x)                    # [B, C*H, L]
        #x = x.view(B, self.hidden_dim, C, L).reshape(B * C, self.hidden_dim, L)
        # ===== tree vs sequential =====
        #if self.use_tree:

        y = self.tree(x)                   # [B*C, H, L]
        # else:
        #     y = x
        #     for blk in self.blocks:
        #         y, _ = blk(y, t_emb=None, f_emb=None)

        h = y.transpose(1, 2)                  # [B*C, L, H]
        h = h.reshape(B, L, C, self.hidden_dim)  # [B, L, C, H]
        # print(out.shape, input.shape,y.shape)
        out = self.out_linear(h).squeeze(-1)   # [B, L, C]
        # if self.init_skip and out.size(-1) == C:
        out = out + input
        return out


@torch.no_grad()
def dog_adaptive(x, Kmax=8, sig0=1.0, ratio=1.6, sd_thr=0.1):
    # x: [B,C,L]  -> IMFs: list of [B,C,L], last = residual
    residual = x
    sig = sig0
    imfs = []
    for k in range(Kmax-1):
        # smooth at current and next scales
        k1 = _gauss1d_kernel(sig, x.device, x.dtype)
        k2 = _gauss1d_kernel(sig*ratio, x.device, x.dtype)
        s1 = F.conv1d(residual, k1.expand(x.size(1),1,-1), padding=k1.size(-1)//2, groups=x.size(1))
        s2 = F.conv1d(residual, k2.expand(x.size(1),1,-1), padding=k2.size(-1)//2, groups=x.size(1))
        band = s1 - s2
        # SD-like stopping
        num = (band - residual).pow(2).sum()
        den = (band.pow(2).sum()).clamp_min(1e-12)
        sd  = (num / den).item()
        imfs.append(band)
        residual = residual - band
        sig *= ratio
        if sd < sd_thr:
            break
    imfs.append(residual)
    return torch.stack(imfs, dim=2)  # [B,C,K,L] (K <= Kmax)