import math
import torch
import torch.nn as nn

class DWResidualBlock(nn.Module):
    """Depthwise-separable residual 1D conv block (causal optional)."""
    def __init__(self, channels, kernel_size=3, dilation=1, dropout=0.1, causal=True, res_scale=0.5):
        super().__init__()
        self.causal = causal
        self.res_scale = res_scale
        pad = (kernel_size - 1) * dilation if causal else ((kernel_size - 1) // 2) * dilation

        self.depthwise = nn.Conv1d(
            channels, channels, kernel_size,
            padding=pad, dilation=dilation, groups=channels
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        # x: (B,C,T)
        y = self.depthwise(x)
        if self.causal:
            cut = y.size(-1) - x.size(-1)
            if cut > 0:
                y = y[:, :, :-cut]
        y = self.pointwise(self.act(y))
        y = self.drop(y)
        y = x + self.res_scale * y
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        return y


class TemporalHeadTCNPlus(nn.Module):
    """Stronger TCN + attention hybrid for temporal decoding."""
    def __init__(self, input_dim, horizon, d=128, num_blocks=4, kernel_size=3,
                 dropout=0.1, causal=True, predict_mode="steps", window_size=None):
        super().__init__()
        self.predict_mode = predict_mode
        self.causal = causal
        self.horizon = horizon

        self.proj = nn.Conv1d(input_dim, d, kernel_size=1)
        self.norm_in = nn.LayerNorm(d)

        dilations = [2 ** i for i in range(num_blocks)]
        self.tcn_branches = nn.ModuleList([
            DWResidualBlock(d, kernel_size=kernel_size, dilation=dil, dropout=dropout,
                            causal=causal, res_scale=0.7)
            for dil in dilations
        ])

        self.temporal_attn = nn.MultiheadAttention(embed_dim=d, num_heads=4, dropout=dropout, batch_first=True)
        self.gate = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.Sigmoid()
        )

        self.pos_embed = nn.Parameter(torch.randn(1, 512, d) * 0.01)
        self.head = nn.Linear(d, horizon)


    def encode_sequence(self, x):
        """Return per-timestep fused features (B, T, d)."""
        B, T, _ = x.shape
        h = self.proj(x.transpose(1, 2)).transpose(1, 2)  # (B,T,d)
        h = self.norm_in(h)

        # Positional encoding
        if self.pos_embed.size(1) < T:
            T_cap = self.pos_embed.size(1)
            h = h[:, -T_cap:, :]
            T = T_cap
        h = h + self.pos_embed[:, :T, :]

        h_tcn = h
        for blk in self.tcn_branches:
            h_tcn = blk(h_tcn.transpose(1, 2)).transpose(1, 2)

        h_attn, _ = self.temporal_attn(h_tcn, h_tcn, h_tcn)
        gate_val = self.gate(torch.cat([h_tcn, h_attn], dim=-1))
        h_fused = gate_val * h_attn + (1 - gate_val) * h_tcn
        return h_fused  # (B,T,d)

    # -------- full forward for prediction --------
    def forward(self, x):
        # x: (B,T,F) where F == input_dim (d)
        h_fused = self.encode_sequence(x)
        feat = h_fused[:, -1, :] if self.causal else h_fused.mean(dim=1)
        out = self.head(feat)
        if self.predict_mode == "steps":
            out = torch.cumsum(out, dim=1)
        return out  # (B,horizon)


class SpatialAggV2(nn.Module):
    """
    Improved per-frame spatial aggregation with edge gating + residuals.
    Shapes:
      tgt:  (B,T,Ft)
      nbr:  (B,T,K,Fn)
      edge: (B,T,K,Fe)
      out:  (B,T,D)
    """
    def __init__(self, Ft, Fn, Fe, D=128, dropout=0.1, negative_slope=0.1):
        super().__init__()
        self.D = int(D)
        self.tgt_proj = nn.Linear(Ft, D)
        self.nbr_proj = nn.Linear(Fn, D)
        self.edge_proj = nn.Linear(Fe, D)

        # attention & gate
        self.q_proj = nn.Linear(D, D)
        self.k_proj = nn.Linear(D, D)
        self.v_proj = nn.Linear(D, D)
        self.edge_gate = nn.Sequential(
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, D),
            nn.Sigmoid()
        )

        self.activation = nn.LeakyReLU(negative_slope=negative_slope)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(D)

    def forward(self, tgt, nbr, edge):
        B, T, Ft = tgt.shape
        K = nbr.size(2)
        BT = B * T

        tgt_f = tgt.reshape(BT, Ft)
        nbr_f = nbr.reshape(BT * K, nbr.size(-1))
        edge_f = edge.reshape(BT * K, edge.size(-1))

        ht = self.tgt_proj(tgt_f).view(BT, 1, self.D)
        hn = self.nbr_proj(nbr_f).view(BT, K, self.D)
        he = self.edge_proj(edge_f).view(BT, K, self.D)

        valid = (edge.view(BT, K, -1).abs().sum(-1) > 0)

        q = self.q_proj(ht)
        k = self.k_proj(hn + he)
        v = self.v_proj(hn)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.D)
        scores = self.activation(scores)
        scores = scores.masked_fill(~valid.unsqueeze(1), -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        gate = self.edge_gate(he)
        gated_v = v * gate

        agg = torch.matmul(attn, gated_v).squeeze(1)
        out = self.ln(agg + ht.squeeze(1))
        return out.view(B, T, self.D)

class MLP(nn.Module):
    """
    A SwiGLU-based Feed-Forward Network.
    """
    def __init__(self, in_dim: int, hidden_dim_multiplier: float = 2/3, dropout: float = 0.1):
        super().__init__()
        # Calculate the intermediate hidden dimension
        # The paper suggests a multiplier of 2/3 for the two linear layers, 
        # making the total hidden dim 4/3 * in_dim * 2 = 8/3 * in_dim
        hidden_dim = int(in_dim * 4 * hidden_dim_multiplier)
        
        self.w1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, in_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # SwiGLU activation: SiLU(w1(x)) * w2(x)
        # SiLU (Swish-1) is x * sigmoid(x)
        activated = nn.functional.silu(self.w1(x)) * self.w2(x)
        return self.dropout(self.w3(activated))

class CrossAttentionFusion(nn.Module):
    """Fuse temporal and spatial embeddings via cross-attention + FF."""
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads,
            dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.ff = MLP(d_model)

    def forward(self, temporal_feats, spatial_feats):
        """temporal_feats, spatial_feats: (B, T, D)"""
        attn_out, _ = self.cross_attn(
            query=temporal_feats, key=spatial_feats, value=spatial_feats
        )
        fused = self.norm(temporal_feats + attn_out)
        fused = self.norm(fused + self.ff(fused))
        return fused


class MyGraphModel(nn.Module):
    def __init__(self, Ft, Fn, Fe, horizon, d_model=128,
                 dropout=0.1, tcn_blocks=4, tcn_kernel=3,
                 negative_slope=0.1, window_size=None):
        super().__init__()
        self.horizon = int(horizon)

        self.spatial_agg = SpatialAggV2(Ft, Fn, Fe, D=d_model,
                                        dropout=dropout,
                                        negative_slope=negative_slope)
        self.temporal_head = TemporalHeadTCNPlus(
            input_dim=d_model, horizon=horizon, d=d_model,
            num_blocks=tcn_blocks, kernel_size=tcn_kernel,
            dropout=dropout, causal=True, predict_mode="steps"
        )
        self.fusion = CrossAttentionFusion(d_model, num_heads=4, dropout=dropout)

        self.x = nn.Linear(d_model, horizon) 
        self.y = nn.Linear(d_model, horizon)  


    def forward(self, tgt, nbr, edge, role=None):
        """
        tgt:  (B,T,Ft)
        nbr:  (B,T,K,Fn)
        edge: (B,T,K,Fe)
        returns:
            dx, dy : (B, horizon) -- cumulative steps (cumsum applied)
        """
       
        spatial_out = self.spatial_agg(tgt, nbr, edge)  # (B,T,D)
        temporal_feats = self.temporal_head.encode_sequence(spatial_out)  # (B,T,D)
        fused = self.fusion(temporal_feats, spatial_out)  # (B,T,D)

        last_feat = fused[:, -1, :]  # (B,D)

        dx_steps = self.x(last_feat)   # (B, horizon)
        dx = torch.cumsum(dx_steps, dim=1)

        dy_steps = self.y(last_feat)   # (B, horizon)
        dy = torch.cumsum(dy_steps, dim=1)

        return dx, dy  # both (B, horizon)