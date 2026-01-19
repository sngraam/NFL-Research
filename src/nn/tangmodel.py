import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class RelPosSpatialSelfAttn(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        # Edge feature MLP (6-dim features -> scalar bias, shared across heads)
        self.edge_mlp = nn.Sequential(
            nn.Linear(6, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, positions=None, sides=None):
        B, T, N, D = x.shape

        # positions must be provided for edge feature computation
        assert positions is not None, "positions (raw x,y coordinates) must be provided"

        # Process each frame independently
        outputs = []
        for t in range(T):
            frame = x[:, t, :, :]  # (B, N, D) - hidden representation
            frame_mask = mask[:, t, :] if mask is not None else None  # (B, N)
            frame_positions = positions[:, t, :, :]  # (B, N, 2) - raw x,y coordinates
            frame_sides = sides[:, t, :] if sides is not None else None  # (B, N) - team/side info

            # Check if this frame is completely padded for any samples in batch
            if frame_mask is not None:
                all_masked = frame_mask.all(dim=1)  # (B,) - True if all tokens in frame are masked

                if all_masked.all():
                    # Entire batch: this frame is completely padded, skip spatial attention
                    outputs.append(torch.zeros(B, N, D, device=x.device, dtype=x.dtype))
                    continue
                elif all_masked.any():
                    # Some samples: this frame is padded, process separately
                    attended = torch.zeros(B, N, D, device=x.device, dtype=x.dtype)
                    valid_idx = ~all_masked

                    # Only process samples with at least one valid token
                    valid_frame = frame[valid_idx]
                    valid_mask = frame_mask[valid_idx]
                    valid_positions = frame_positions[valid_idx]  # Extract from positions parameter
                    valid_sides = frame_sides[valid_idx] if frame_sides is not None else None  # Extract sides
                    valid_edge_features = self.compute_edge_features(valid_positions, valid_sides)

                    attended[valid_idx] = self.spatial_attention(
                        valid_frame, valid_edge_features, valid_mask
                    )
                    outputs.append(attended)
                    continue

            # Normal case: all samples have at least one valid token in this frame
            # Compute edge features from raw coordinates and sides
            edge_features = self.compute_edge_features(frame_positions, frame_sides)  # (B, N, N, 6)

            # Self-attention with edge bias
            attended = self.spatial_attention(frame, edge_features, frame_mask)  # (B, N, D)

            outputs.append(attended)

        out = torch.stack(outputs, dim=1)  # (B, T, N, D)
        return out

    def compute_edge_features(self, positions, sides=None):

        B, N, _ = positions.shape

        # Pairwise differences
        pos_i = positions.unsqueeze(2)  # (B, N, 1, 2)
        pos_j = positions.unsqueeze(1)  # (B, 1, N, 2)

        dx = pos_j[:, :, :, 0] - pos_i[:, :, :, 0]  # (B, N, N)
        dy = pos_j[:, :, :, 1] - pos_i[:, :, :, 1]  # (B, N, N)
        dist = torch.sqrt(dx ** 2 + dy ** 2 + 1e-6)  # (B, N, N)

        # Normalize to [0, 1] by clipping to 30 yards (typical neighbor radius)
        dx_norm = dx / 30.0
        dy_norm = dy / 30.0
        dist_norm = torch.clamp(dist, 0.0, 30.0) / 30.0

        # Bearing (directional information)
        bearing = torch.atan2(dy, dx)  # (B, N, N)
        bearing_sin = torch.sin(bearing)
        bearing_cos = torch.cos(bearing)

        # NEW: Compute same_side from sides information
        if sides is not None:
            # sides: (B, N) with values 0 (Offense) or 1 (Defense)
            side_i = sides.unsqueeze(2)  # (B, N, 1)
            side_j = sides.unsqueeze(1)  # (B, 1, N)
            same_side = (side_i == side_j).float()  # (B, N, N), 1.0 if same side, 0.0 if different
        else:
            # Fallback: all zeros (no team info)
            same_side = torch.zeros_like(dx_norm)

        edge_features = torch.stack([
            dx_norm, dy_norm, dist_norm,
            bearing_sin, bearing_cos, same_side
        ], dim=-1)  # (B, N, N, 6)

        return edge_features

    def spatial_attention(self, x, edge_features, mask=None):
        return self._compute_attention(x, edge_features, mask)

    def _compute_attention(self, x, edge_features, mask=None):
        """
        Helper method to compute attention (assumes at least one token is unmasked).
        """
        B, N, D = x.shape

        # Project Q, K, V
        Q = self.q_proj(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, N, d_k)
        K = self.k_proj(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, N, d_k)
        V = self.v_proj(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, N, d_k)

        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)  # (B, H, N, N)

        # Edge feature bias (scalar, shared across all heads)
        edge_bias = self.edge_mlp(edge_features).squeeze(-1)  # (B, N, N)
        edge_bias = edge_bias.unsqueeze(1)  # (B, 1, N, N) - broadcast to all heads

        scores = scores + edge_bias

        # Apply mask
        if mask is not None:
            # mask: (B, N) -> (B, 1, 1, N) for broadcasting
            mask_expanded = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
            scores = scores.masked_fill(mask_expanded, float('-inf'))

        # Softmax
        attn_weights = F.softmax(scores, dim=-1)  # (B, H, N, N)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        out = torch.matmul(attn_weights, V)  # (B, H, N, d_k)

        # Concatenate heads
        out = out.transpose(1, 2).contiguous().view(B, N, D)  # (B, N, D)

        # Output projection
        out = self.o_proj(out)

        return out


class TemporalEncoder(nn.Module):


    def __init__(self, d_model, n_layers, n_heads, d_ff, dropout=0.1, attention_dropout=0.1):
        super().__init__()

        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True  # Pre-LN for better stability
            )
            for _ in range(n_layers)
        ])

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):

        out = x

        for layer in self.layers:
            out = layer(out, src_key_padding_mask=mask)

        return out


class STModel(nn.Module):

    def __init__(self, input_dim, horizon,
                 d_model=128, n_layers=2, n_heads=4, d_ff=512,
                 dropout=0.1, attention_dropout=0.1):
        super().__init__()

        self.input_dim = input_dim
        self.horizon = horizon
        self.d_model = d_model

        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.BatchNorm1d(d_model)
        )
       
        self.pos_encoding = nn.Parameter(torch.randn(1, 10, d_model) * 0.02)
        self.spatial_attn = RelPosSpatialSelfAttn(d_model, n_heads, attention_dropout)
        self.temporal_encoder = TemporalEncoder(
            d_model, n_layers, n_heads, d_ff, dropout, attention_dropout
        )

        self.pool_ln = nn.LayerNorm(d_model)
        self.pool_attn = nn.MultiheadAttention(
            d_model, num_heads=n_heads, batch_first=True, dropout=attention_dropout
        )
        
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, horizon * 2)
        )

    def forward(self, x, mask=None, sides=None):

        B, T, N, D = x.shape

       
        positions = x[:, :, :, -2:].clone()  # (B, T, N, 2) - raw x,y for edge features

        x = self.input_proj(x)  # (B, T, N, d_model)
        x_spatial = self.spatial_attn(x, mask, positions=positions, sides=sides)  # (B, T, N, d_model)

        x_target = x_spatial[:, :, 0, :]  # (B, T, d_model)

    
        temporal_mask = mask[:, :, 0] if mask is not None else None  # (B, T)

        x_conv = x_target.transpose(1, 2)  # (B, d_model, T)
        x_conv = self.temporal_conv(x_conv)  # (B, d_model, T)
        x_target = x_conv.transpose(1, 2)  # (B, T, d_model)

        
        x_target = x_target + self.pos_encoding[:, :T, :]  # (B, T, d_model)
        x_temporal = self.temporal_encoder(x_target, temporal_mask)  # (B, T, d_model)

        global_pool = x_temporal.mean(dim=1)  # (B, d_model)

        q = self.pool_query.expand(B, -1, -1)  # (B, 1, d_model)
        h_norm = self.pool_ln(x_temporal)  # (B, T, d_model)
        attn_pool, _ = self.pool_attn(q, h_norm, h_norm)  # (B, 1, d_model)
        attn_pool = attn_pool.squeeze(1)  # (B, d_model)

        ctx = 0.5 * (global_pool + attn_pool)  # (B, d_model)

        out = self.output_proj(ctx)  # (B, H*2)
        out = out.view(B, self.horizon, 2)  # (B, H, 2)

        out = torch.cumsum(out, dim=1)  # (B, H, 2)
        reg_loss = torch.tensor(0.0, device=x.device)

        return out, reg_loss