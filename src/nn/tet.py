import torch
import torch.nn as nn
import math


class TemporalTransformerHead(nn.Module):
    def __init__(self, input_dim, horizon, d=192, n_heads=4, depth=2,
                 dropout=0.1, predict_mode="steps", window_size=None):
        super().__init__()
        self.horizon = horizon
        self.predict_mode = predict_mode
        self.proj_in = nn.Linear(input_dim, d)
        max_len = window_size or 512
        self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.01)
        encoder_layers = nn.ModuleList()
        for _ in range(depth):
            encoder_layers.append(nn.ModuleDict({
                "attn": nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True),
                "ln1": nn.LayerNorm(d),
                "ff": nn.Sequential(
                    nn.Linear(d, d * 4),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d * 4, d)
                ),
                "ln2": nn.LayerNorm(d)
            }))
        self.layers = encoder_layers
        self.head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, horizon)
        )

    def _causal_mask(self, length, device):
        return torch.triu(torch.ones(length, length, device=device, dtype=torch.bool), diagonal=1)

    def encode_sequence(self, x):
        B, T, _ = x.shape
        h = self.proj_in(x)
        T_cap = min(T, self.pos.size(1))
        pos = self.pos[:, :T_cap, :]
        h = h[:, -T_cap:, :] + pos
        causal = self._causal_mask(T_cap, x.device)
        for blk in self.layers:
            attn_out, _ = blk["attn"](h, h, h, attn_mask=causal)
            h = blk["ln1"](h + attn_out)
            ff_out = blk["ff"](h)
            h = blk["ln2"](h + ff_out)
        return h

    def forward(self, x):
        h = self.encode_sequence(x)
        feat = h[:, -1, :]
        out = self.head(feat)
        if self.predict_mode == "steps":
            out = torch.cumsum(out, dim=1)
        return out
        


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


class TET(nn.Module):
    def __init__(self, Ft, Fn, Fe, horizon, d_model=128,
                 dropout=0.1,
                 negative_slope=0.1, window_size=None):
        super().__init__()
        self.horizon = int(horizon)
        self.spatial_agg = SpatialAggV2(Ft, Fn, Fe, D=d_model,
                                        dropout=dropout,
                                        negative_slope=negative_slope)
        self.temporal_head = TemporalTransformerHead(
            input_dim=d_model,
            horizon=horizon,
            d=d_model,
            n_heads=4,
            depth=2,
            dropout=dropout,
            predict_mode="steps",
            window_size=window_size
        )
        self.fusion = CrossAttentionFusion(d_model, num_heads=4, dropout=dropout)
        self.x = nn.Linear(d_model, horizon)
        self.y = nn.Linear(d_model, horizon)

    def forward(self, tgt, nbr, edge, role=None):
        spatial_out = self.spatial_agg(tgt, nbr, edge)  # (B,T,D)
        temporal_feats = self.temporal_head.encode_sequence(spatial_out)  # (B,T',D)
        spatial_ctx = spatial_out[:, -temporal_feats.size(1):, :]
        fused = self.fusion(temporal_feats, spatial_ctx)  # (B,T',D)
        last_feat = fused[:, -1, :]
        dx_steps = self.x(last_feat)
        dx = torch.cumsum(dx_steps, dim=1)
        dy_steps = self.y(last_feat)
        dy = torch.cumsum(dy_steps, dim=1)
        return dx, dy