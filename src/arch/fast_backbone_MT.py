import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------
# utils
# -----------------------------
def _same_pad_1d(k, d=1): return (k - 1) * d // 2

@torch.no_grad()
def diffuse_multiscale_plus(x, K=6, steps0=1, grow=2, ks0=3, kgrow=2, dil0=1, dilgrow=1,
                            causal=False, schedule=None):
    """Simple Gaussian-like FIR pyramid -> K bands, sums back to x. Keeps grads off."""
    B,C,L = x.shape
    dev,dt = x.device,x.dtype
    def make_kernel(k):
        k = int(k) | 1
        w = torch.ones(1,1,k, device=dev, dtype=dt); w = w / w.sum()
        return w.repeat(C,1,1)
    def smooth(inp, w, dil, n):
        y = inp
        for _ in range(n):
            if causal:
                pad = dil*(w.size(-1)-1)
                y = F.conv1d(F.pad(y,(pad,0),mode='replicate'), w, dilation=dil, groups=C)
            else:
                pad = dil*(w.size(-1)-1)//2
                y = F.conv1d(F.pad(y,(pad,pad),mode='reflect'), w, dilation=dil, groups=C)
        return y
    lows, prev = [], x
    for lvl in range(max(1, K-1)):
        steps = schedule[lvl] if schedule is not None else max(1, int(steps0*(grow**lvl)))
        ks    = max(3, int(round(ks0*(kgrow**lvl))) | 1)
        dil   = max(1, int(round(dil0*(dilgrow**lvl))))
        w     = make_kernel(ks)
        low   = smooth(prev, w, dil, steps)
        lows.append(low); prev = low
    bands = [x - lows[0]]
    for i in range(1, len(lows)): bands.append(lows[i-1] - lows[i])
    bands.append(lows[-1])
    return torch.stack(bands, dim=2)  # [B,C,K,L]

# -----------------------------
# Per-channel series norm & MLP head (root forecast)
# -----------------------------
class SeriesNorm(nn.Module):
    """
    Per-(B,C) z-norm over the *time* axis.
    layout='BCL'  -> expects x:[B,C,L]  (time is last dim)
    layout='BLC'  -> expects x:[B,L,C]  (time is middle dim)
    """
    def __init__(self, eps: float = 1e-5, layout: str = "BCL"):
        super().__init__()
        assert layout in ("BCL", "BLC")
        self.eps = eps
        self.layout = layout

    def forward(self, x):
        # NaN检测和修复
        if not torch.isfinite(x).all():
            print(f"[SeriesNorm] Input contains NaN/Inf, cleaning...")
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        
        if self.layout == "BCL":
            # x: [B,C,L], time = -1
            mu  = x.mean(dim=-1, keepdim=True)
            sig = x.std (dim=-1, keepdim=True).clamp_min(self.eps)
        else:
            # x: [B,L,C], time = 1
            mu  = x.mean(dim=1, keepdim=True)
            sig = x.std (dim=1, keepdim=True).clamp_min(self.eps)
        
        # 检查统计量是否有效
        if not torch.isfinite(mu).all() or not torch.isfinite(sig).all():
            print(f"[SeriesNorm] Statistics contain NaN/Inf, using fallback...")
            mu = torch.zeros_like(mu)
            sig = torch.ones_like(sig)
        
        normalized = (x - mu) / sig
        
        # 检查归一化结果
        if not torch.isfinite(normalized).all():
            print(f"[SeriesNorm] Normalized output contains NaN/Inf, using identity...")
            normalized = x  # 如果归一化失败，返回原始数据
        
        return normalized, (mu, sig)

    def invert(self, y, stats):
        mu, sig = stats
        result = y * sig + mu
        
        # 检查反归一化结果
        if not torch.isfinite(result).all():
            print(f"[SeriesNorm] Invert output contains NaN/Inf, using y...")
            result = y  # 如果反归一化失败，返回y
        
        return result


class ChannelMLP(nn.Module):
    """Shared per-channel MLP: R^L -> R^H."""
    def __init__(self, context_length, pred_len, hidden=256, depth=2, dropout=0.0):
        super().__init__()
        L,H = context_length, pred_len
        layers = [nn.Linear(L, hidden), nn.SiLU()]
        for _ in range(max(0, depth-2)):
            layers += [nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Dropout(dropout), nn.Linear(hidden, H)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):  # [B,C,L] -> [B,C,H]
        B,C,L = x.shape
        y = self.net(x.reshape(B*C, L))
        return y.view(B,C,-1)

# -----------------------------
# Leaf block (conv residual)
# -----------------------------
class TreeConvLeaf(nn.Module):
    def __init__(self, ch, kernel_size=5, dilation=1, dropout=0.0, causal=False):
        super().__init__()
        self.causal = causal; self.dilation = dilation
        self.dw = nn.Conv1d(ch, ch, kernel_size,
                            padding=0 if causal else _same_pad_1d(kernel_size, dilation),
                            dilation=dilation, groups=ch)
        self.pw_in  = nn.Conv1d(ch, 2*ch, 1)
        self.pw_out = nn.Conv1d(ch, ch, 1)
        self.norm   = nn.LayerNorm(ch)
        self.drop   = nn.Dropout(dropout)
    def forward(self, x):  # [B,C,L]
        if self.causal:
            pad = (self.dw.kernel_size[0]-1)*self.dilation
            h = self.dw(F.pad(x,(pad,0)))
        else:
            h = self.dw(x)
        h = self.pw_in(h); g, v = h.chunk(2, dim=1)
        h = torch.sigmoid(g) * v
        h = self.pw_out(h)
        h = self.norm(h.transpose(1,2)).transpose(1,2)
        h = self.drop(h)
        return x + h

# -----------------------------
# IMF features (channel-separated): [B,C,K,L] -> [B,C,K,F]
# -----------------------------
class IMFTimeFeatChannelSep(nn.Module):
    def __init__(self, C, feat_ch=16, k=5):
        super().__init__()
        pad = k//2
        self.conv1 = nn.Conv1d(C, C*feat_ch, k, padding=pad, groups=C, bias=False)
        self.act1  = nn.SiLU()
        self.conv2 = nn.Conv1d(C*feat_ch, C*feat_ch, 1, groups=C, bias=False)
        self.act2  = nn.SiLU()
        self.pool  = nn.AdaptiveAvgPool1d(1)
        self.C, self.F = C, feat_ch
    def forward(self, imfs):  # [B,C,K,L] -> [B,C,K,F]
        B,C,K,L = imfs.shape
        z = imfs.permute(0,2,1,3).reshape(B*K, C, L)              # [B*K,C,L]
        h = self.pool(self.act2(self.conv2(self.act1(self.conv1(z)))))  # [B*K,C*F,1]
        return h.view(B,K,C,self.F).permute(0,2,1,3).contiguous()       # [B,C,K,F]

# -----------------------------
# Channel-separated emission net: feats -> log p(x_v | z=k)
# -----------------------------
class GroupLinear(nn.Module):
    def __init__(self, in_features, out_features, C):
        super().__init__()
        self.W = nn.Parameter(torch.empty(C, out_features, in_features))
        self.b = nn.Parameter(torch.zeros(C, out_features))
        nn.init.kaiming_uniform_(self.W, a=math.sqrt(5))
        bound = 1 / math.sqrt(in_features)
        nn.init.uniform_(self.b, -bound, bound)
    def forward(self, x):  # [B,C,K,F] -> [B,C,K,O]
        return torch.einsum('bckf,cof->bcko', x, self.W) + self.b[:,None,:]

class ChannelSepEmissionMLP(nn.Module):
    def __init__(self, F, hidden, C):
        super().__init__()
        self.fc1 = GroupLinear(F, hidden, C)
        self.fc2 = GroupLinear(hidden, 1, C)
        self.act = nn.SiLU()
    def forward(self, feats):  # [B,C,K,F] -> [B,C,K] (log-likelihood up to const)
        h = self.act(self.fc1(feats))
        return self.fc2(h).squeeze(-1)

# -----------------------------
# HMT parameters π, A (per channel)
# -----------------------------
class HMTParams(nn.Module):
    def __init__(self, C, K):
        super().__init__()
        self.pi_logits = nn.Parameter(torch.zeros(C, K))     # [C,K]
        self.A_logits  = nn.Parameter(torch.zeros(C, K, K))  # [C,Kp,Kc]
    def log_pi(self): return F.log_softmax(self.pi_logits, dim=-1)
    def log_A(self):  return F.log_softmax(self.A_logits, dim=-1)  # softmax over child

# -----------------------------
# Hidden-Markov-Tree over time splits
# -----------------------------
class TimeTreeHMT(nn.Module):
    def __init__(self, C, total_depth, depth, leaf_factory,
                 K_imf=6, steps0=1, grow=2, overlap=8, causal=False,
                 feat_ch=16, emit_hidden=32,
                 pred_len=None, seq_len=None,
                 use_mlp_head=True, mlp_hidden=256, mlp_depth=2, mlp_dropout=0.0, mlp_use_norm=True):
        super().__init__()
        self.depth = int(depth); self.total_depth = int(total_depth)
        self.C = int(C); self.K = int(K_imf)
        self.overlap = int(overlap); self.causal = bool(causal)
        self.steps0 = int(steps0); self.grow = float(grow)

        self.hmt      = HMTParams(C=self.C, K=self.K)
        self.band_feat= IMFTimeFeatChannelSep(C=self.C, feat_ch=feat_ch, k=5)
        self.emitter  = ChannelSepEmissionMLP(F=feat_ch, hidden=emit_hidden, C=self.C)

        self.pred_len = None if pred_len is None else int(pred_len)
        self.seq_len  = None if seq_len  is None else int(seq_len)
        self.use_head = bool(use_mlp_head and (self.depth==self.total_depth) and
                             (self.pred_len is not None) and (self.seq_len is not None))
        if self.use_head:
            self.head_norm = SeriesNorm() if mlp_use_norm else None
            self.head_mlp  = ChannelMLP(self.seq_len, self.pred_len,
                                        hidden=mlp_hidden, depth=mlp_depth, dropout=mlp_dropout)

        if self.depth == 0:
            self.leaf = leaf_factory(C); self.left = self.right = None
        else:
            self.left  = TimeTreeHMT(C, total_depth, depth-1, leaf_factory,
                                     K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                     overlap=overlap, causal=causal,
                                     feat_ch=feat_ch, emit_hidden=emit_hidden,
                                     pred_len=pred_len, seq_len=seq_len,
                                     use_mlp_head=use_mlp_head, mlp_hidden=mlp_hidden,
                                     mlp_depth=mlp_depth, mlp_dropout=mlp_dropout, mlp_use_norm=mlp_use_norm)
            self.right = TimeTreeHMT(C, total_depth, depth-1, leaf_factory,
                                     K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                     overlap=overlap, causal=causal,
                                     feat_ch=feat_ch, emit_hidden=emit_hidden,
                                     pred_len=pred_len, seq_len=seq_len,
                                     use_mlp_head=use_mlp_head, mlp_hidden=mlp_hidden,
                                     mlp_depth=mlp_depth, mlp_dropout=mlp_dropout, mlp_use_norm=mlp_use_norm)
            self.mix = nn.Identity()

    # ----- split / stitch -----
    def _split_with_overlap(self, x):
        B,C,L = x.shape
        mid = L//2
        ov  = min(self.overlap, mid, L-mid)
        l0,l1 = 0, mid+ov
        r0,r1 = mid-ov, L
        return x[...,l0:l1], x[...,r0:r1], (l0,l1,r0,r1,ov,L)
    def _stitch(self, yL, yR, meta):
        l0,l1,r0,r1,ov,L = meta
        B,C = yL.shape[:2]
        y = yL.new_zeros(B,C,L)
        if r0>0: y[...,:r0] = yL[...,:r0]
        if r1>l1: y[...,l1:r1] = yR[...,(l1-r0):(r1-r0)]
        m = l1 - r0
        if m>0:
            t = torch.linspace(0,1,m,device=y.device,dtype=y.dtype)
            y[...,r0:l1] = yL[...,r0:l1]*(1-t) + yR[...,:m]*t
        return y

    # ----- decomposition -----
    def _decompose(self, x):                 # [B,C,L] -> [B,C,K,L]
        # NaN检测和修复
        if not torch.isfinite(x).all():
            print(f"[_decompose] Input contains NaN/Inf, cleaning...")
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        
        result = diffuse_multiscale_plus(x, K=self.K, steps0=self.steps0, grow=self.grow, causal=self.causal)
        
        # 检查分解结果并修复NaN
        if not torch.isfinite(result).all():
            print(f"[_decompose] Output contains NaN/Inf, cleaning...")
            result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        return result

    # ----- upward messages -----
    def _upward(self, x):
        if self.depth == 0:
            imfs  = self._decompose(x)                 # [B,C,K,L]
            feats = self.band_feat(imfs)               # [B,C,K,F]
            logphi = self.emitter(feats)               # [B,C,K]
            logA = self.hmt.log_A().unsqueeze(0)       # [1,C,K,K]
            log_m_to_parent = torch.logsumexp(logA + logphi.unsqueeze(-2), dim=-1)  # [B,C,K]
            return {'log_lambda':logphi, 'log_m_to_parent':log_m_to_parent, 'children':None, 'meta':None}

        xL,xR,meta = self._split_with_overlap(x)
        infoL = self.left._upward(xL)
        infoR = self.right._upward(xR)

        # optional self emission (set to 0. for child-only)
        imfs  = self._decompose(x)
        feats = self.band_feat(imfs)
        logphi = self.emitter(feats)                   # [B,C,K]

        log_lambda = logphi + infoL['log_m_to_parent'] + infoR['log_m_to_parent']  # [B,C,K]
        logA = self.hmt.log_A().unsqueeze(0)
        log_m_to_parent = torch.logsumexp(logA + log_lambda.unsqueeze(-2), dim=-1)
        return {'log_lambda':log_lambda, 'log_m_to_parent':log_m_to_parent, 'children':(infoL,infoR), 'meta':meta}

    # ----- downward posteriors -----
    def _downward(self, info, log_post_parent=None, posts=None, path=""):
        if posts is None: posts = {}
        if self.depth == self.total_depth:  # root
            log_post = self.hmt.log_pi().unsqueeze(0) + info['log_lambda']   # [B,C,K]
            log_post = log_post - torch.logsumexp(log_post, dim=-1, keepdim=True)
        else:
            logA = self.hmt.log_A().unsqueeze(0)  # [1,C,Kp,Kc]
            # child posterior requires downward message from parent:
            # log_down(kc) = logsum_kp [ log_post_parent(kp) - log_m_to_parent_self(kp) + logA(kp,kc) ]
            log_down = torch.logsumexp(
                log_post_parent.unsqueeze(-1) - info['log_m_to_parent'].unsqueeze(-1) + logA, dim=-2
            )
            log_post = info['log_lambda'] + log_down
            log_post = log_post - torch.logsumexp(log_post, dim=-1, keepdim=True)
        posts[path] = log_post
        if info['children'] is not None:
            infoL, infoR = info['children']
            self.left._downward(infoL, log_post, posts, path+"L")
            self.right._downward(infoR, log_post, posts, path+"R")
        return posts

    # ----- posterior-routed reconstruction -----
    @staticmethod
    def _sum_bands(imfs, w): return (imfs * w.unsqueeze(-1)).sum(dim=2)
    def _route_with_posts(self, x, posts, path=""):
        if self.depth == 0: return self.leaf(x)
        xL_raw,xR_raw,meta = self._split_with_overlap(x)
        wL = posts[path+"L"].exp(); wR = posts[path+"R"].exp()  # [B,C,K]
        imfsL = self._decompose(xL_raw); xL = self._sum_bands(imfsL, wL)
        imfsR = self._decompose(xR_raw); xR = self._sum_bands(imfsR, wR)
        yL = self.left._route_with_posts(xL, posts, path+"L")
        yR = self.right._route_with_posts(xR, posts, path+"R")
        return self._stitch(yL, yR, meta)

    # ----- public forward -----
    def forward(self, x, mode="route"):  # x: [B,C,L]
        info_up = self._upward(x)
        posts   = self._downward(info_up)
        y_ctx   = self._route_with_posts(x, posts, path="")  # [B,C,L]
        if (mode=="forecast") and self.use_head:
            z = y_ctx
            if self.head_norm is not None:
                zn, stats = self.head_norm(z)
                y = self.head_mlp(zn)
                y = self.head_norm.invert(y, stats)
            else:
                y = self.head_mlp(z)
            return y  # [B,C,H]
        return y_ctx

# -----------------------------
# TimeSplitBackboneHMT
# -----------------------------
class TimeSplitBackboneHMT(nn.Module):
    """
    Input:  x [B, L, C]
    route   -> returns denoised context [B, L, C]
    forecast-> returns horizon        [B, H, C]
    """
    def __init__(self,
                 input_dim: int,
                 context_length: int,
                 pred_len: int | None,
                 tree_depth: int = 2,
                 overlap: int = 8,
                 K_imf: int = 6,
                 causal: bool = False,
                 leaf_kernel: int = 7,
                 feat_ch: int = 16,
                 emit_hidden: int = 32,
                 use_head_norm: bool = True,
                 mlp_hidden: int = 256,
                 mlp_depth: int = 2,
                 mlp_dropout: float = 0.0,
                 use_backbone_norm: bool = True):
        super().__init__()
        self.C  = input_dim
        self.L  = context_length
        self.H  = pred_len
        self.backbone_norm = SeriesNorm() if use_backbone_norm else None

        def leaf_factory(C):
            return TreeConvLeaf(C, kernel_size=leaf_kernel, dropout=0.0, causal=causal)

        self.tree = TimeTreeHMT(
            C=input_dim, total_depth=tree_depth, depth=tree_depth,
            leaf_factory=leaf_factory,
            K_imf=K_imf, steps0=1, grow=4,
            overlap=overlap, causal=causal,
            feat_ch=feat_ch, emit_hidden=emit_hidden,
            pred_len=pred_len, seq_len=context_length,
            use_mlp_head=True, mlp_hidden=mlp_hidden, mlp_depth=mlp_depth,
            mlp_dropout=mlp_dropout, mlp_use_norm=use_head_norm
        )

    def forward(self, x, tk=None, features=None, mode="route"):  # x: [B,L,C]
        B,L,C = x.shape
        assert C == self.C, f"expected C={self.C}, got {C}"
        x_ch = x.transpose(1,2).contiguous()  # [B,C,L]

        if mode == "forecast":
            assert self.H is not None, "pred_len is None for forecast mode."
            # (optional) normalize whole context before tree
            if self.backbone_norm:
                xn, stats = self.backbone_norm(x_ch)
                y  = self.tree(xn, mode="forecast")      # [B,C,H]
                y  = self.backbone_norm.invert(y, stats) # denorm horizon
            else:
                y  = self.tree(x_ch, mode="forecast")
            return y.transpose(1,2).contiguous()         # [B,H,C]

        # route (context denoise/transform)
        if self.backbone_norm:
            xn, stats = self.backbone_norm(x_ch)
            y_ctx = self.tree(xn, mode="route")          # [B,C,L]
            y_out = self.backbone_norm.invert(y_ctx + xn, stats)
        else:
            y_ctx = self.tree(x_ch, mode="route")
            y_out = y_ctx + x_ch
        return y_out.transpose(1,2).contiguous()         # [B,L,C]
