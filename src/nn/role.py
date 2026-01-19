import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    A Root Mean Square Normalization layer.
    This is a simplified and more efficient alternative to LayerNorm.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) # The learnable gain

    def _norm(self, x):
        # Compute the root-mean-square of the input
        # rsqrt is reciprocal square root: 1 / sqrt(x)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        # Apply the normalization and the learnable gain
        return self._norm(x.float()).type_as(x) * self.weight
    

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
    
class SpatioTemporalBlock(nn.Module):
    def __init__(self, hidden_dim, n_heads, dropout, num_roles):
        super().__init__()
        self.spatial_attn = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.temporal_attn = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        
        self.spatial_norm = RMSNorm(hidden_dim)
        self.temporal_norm = RMSNorm(hidden_dim)
        self.ffn_norm = RMSNorm(hidden_dim)
        self.mlp = MLP(in_dim=hidden_dim, dropout=dropout)
        
        self.role_embedding_dim = 8
        self.query_role_embedder = nn.Embedding(num_roles, self.role_embedding_dim)
        self.key_role_embedder = nn.Embedding(num_roles, self.role_embedding_dim)
        
        relative_feature_dim = 4 + (2 * self.role_embedding_dim)
        self.relative_pos_embed = nn.Sequential(
            nn.Linear(relative_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_heads)
        )

    # The forward pass now accepts `kinematics` and `role_codes`
    def forward(self, x, kinematics, role_codes):
        b, s, p, f = x.shape
        

        spatial_in = x.reshape(b * s, p, f)
        kinematics_flat = kinematics.reshape(b * s, p, 4) # Shape: [B*S, Players, 4]
        roles_flat = role_codes.reshape(b * s, p).long()

        coords_flat = kinematics_flat[..., :2]
        delta_pos = coords_flat.unsqueeze(2) - coords_flat.unsqueeze(1)
        distance = torch.norm(delta_pos, dim=-1).unsqueeze(-1)
        angle = torch.atan2(delta_pos[..., 1], delta_pos[..., 0]).unsqueeze(-1)

        velocity_flat = kinematics_flat[..., 2:]
        delta_vel = velocity_flat.unsqueeze(2) - velocity_flat.unsqueeze(1)
        dvx = delta_vel[..., 0].unsqueeze(-1)
        dvy = delta_vel[..., 1].unsqueeze(-1)
        
        query_roles = self.query_role_embedder(roles_flat).unsqueeze(2).expand(-1, -1, p, -1)
        key_roles = self.key_role_embedder(roles_flat).unsqueeze(1).expand(-1, p, -1, -1)
        
        relative_features = torch.cat([distance, angle, dvx, dvy, query_roles, key_roles], dim=-1)

        attn_bias_4d = self.relative_pos_embed(relative_features).permute(0, 3, 1, 2)
        n_spatial_batches, n_heads, p_seq, _ = attn_bias_4d.shape
        attn_bias_3d = attn_bias_4d.reshape(n_spatial_batches * n_heads, p_seq, p_seq)
        
        spatial_res, _ = self.spatial_attn(spatial_in, spatial_in, spatial_in, attn_mask=attn_bias_3d)
        x = self.spatial_norm(x + spatial_res.reshape(b, s, p, f))

        temporal_in = x.permute(0, 2, 1, 3).reshape(b * p, s, f)
        temporal_res, _ = self.temporal_attn(temporal_in, temporal_in, temporal_in)
        temporal_res = temporal_res.reshape(b, p, s, f).permute(0, 2, 1, 3)
        x = self.temporal_norm(x + temporal_res)

        x = self.ffn_norm(x + self.mlp(x))
        return x


class SpatioTemporalTransformer(nn.Module):

    def __init__(self, input_dim, hidden_dim, horizon, n_layers=2, n_heads=4, dropout=0.1, window_size=10,
                 num_roles=0, role_embed_dim=8):
        super().__init__()
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        
        self.role_feature_embed = nn.Embedding(num_roles, role_embed_dim)
        total_input_dim = input_dim + role_embed_dim
        self.input_proj = nn.Linear(total_input_dim, hidden_dim)
        
        self.temporal_pos_encoder = nn.Parameter(torch.randn(1, window_size, 1, hidden_dim))
        
        self.blocks = nn.ModuleList([
            SpatioTemporalBlock(hidden_dim, n_heads, dropout, num_roles) for _ in range(n_layers)
        ])
        self.head = nn.Linear(hidden_dim, horizon * 2)

    def forward(self, x_features, kinematics, role_ids): # player_ids is GONE
        
        # Get only the role embeddings
        r_embed = self.role_feature_embed(role_ids)
        x_enhanced = torch.cat([x_features, r_embed], dim=-1)
        
        x = self.input_proj(x_enhanced)
        x = x + self.temporal_pos_encoder
        
        for block in self.blocks:
            x = block(x, kinematics, role_ids)
            
        x_last_step = x[:, -1, :, :]
        pred_flat = self.head(x_last_step)
        pred_delta = pred_flat.reshape(-1, x.size(2), self.horizon, 2).permute(0, 2, 1, 3)
        return pred_delta
