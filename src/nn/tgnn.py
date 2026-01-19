import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from gnn import TemporalHeadTCNPlus, SpatialAggV2, CrossAttentionFusion


class TGNN(nn.Module):
    def __init__(self, Ft, Fn, Fe, horizon, d_model=192,
                 dropout=0.15, tcn_blocks=2, tcn_kernel=4,
                 negative_slope=0.2, window_size=None, use_unified_input=True, cfg=None):
        super().__init__()
        self.horizon = int(horizon)
        self.cfg = cfg
        self.use_unified_input = use_unified_input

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
        
        # Cache feature indices for edge computation
        self._cache_feature_indices()

    def _cache_feature_indices(self):
        """Cache feature indices from FEATURE_WHITELIST for edge computation."""
        self.velocity_x_idx = 4
        self.velocity_y_idx = 5
        self.distance_to_ball_idx = 13  # After is_passer (index 12)
        self.ball_direction_x_idx = 14  # After distance_to_ball
        self.ball_direction_y_idx = 15  # After ball_direction_x

    def _compute_edge_attrs(self, tgt_pos, nbr_pos, features, sides):
        """
        Compute edge attributes from unified features format.
        
        Args:
            tgt_pos: (B, T, 2) - target player raw coordinates
            nbr_pos: (B, T, K, 2) - neighbor raw coordinates
            features: (B, T, N, D) - full features, D=101 (99 standardized + 2 raw x,y)
            sides: (B, T, N) - team/side information
        
        Returns:
            edge: (B, T, K, 9) - edge attributes [dx, dy, dvx, dvy, dist, same_team, t2b_dx, t2b_dy, t2b_dist]
        """
        B, T, K, _ = nbr_pos.shape
        
        # Relative position
        tgt_pos_expanded = tgt_pos.unsqueeze(2)  # (B, T, 1, 2)
        dx = nbr_pos[:, :, :, 0] - tgt_pos_expanded[:, :, :, 0]  # (B, T, K)
        dy = nbr_pos[:, :, :, 1] - tgt_pos_expanded[:, :, :, 1]  # (B, T, K)
        dist = torch.sqrt(dx**2 + dy**2 + 1e-6)  # (B, T, K)
        
        # Relative velocity (from features)
        tgt_vx = features[:, :, 0, self.velocity_x_idx]  # (B, T)
        tgt_vy = features[:, :, 0, self.velocity_y_idx]  # (B, T)
        nbr_vx = features[:, :, 1:, self.velocity_x_idx]  # (B, T, K)
        nbr_vy = features[:, :, 1:, self.velocity_y_idx]  # (B, T, K)
        
        dvx = nbr_vx - tgt_vx.unsqueeze(-1)  # (B, T, K)
        dvy = nbr_vy - tgt_vy.unsqueeze(-1)  # (B, T, K)
        
        # Team information
        tgt_side = sides[:, :, 0]  # (B, T)
        nbr_sides = sides[:, :, 1:]  # (B, T, K)
        same_team = (nbr_sides == tgt_side.unsqueeze(-1)).float()  # (B, T, K)
        
        # Ball-related information (from features)
        tgt_ball_dist = features[:, :, 0, self.distance_to_ball_idx]  # (B, T)
        tgt_ball_dir_x = features[:, :, 0, self.ball_direction_x_idx]  # (B, T)
        tgt_ball_dir_y = features[:, :, 0, self.ball_direction_y_idx]  # (B, T)
        
        # Calculate ball_dx, ball_dy (direction * distance)
        tgt_ball_dx = tgt_ball_dir_x * tgt_ball_dist  # (B, T)
        tgt_ball_dy = tgt_ball_dir_y * tgt_ball_dist  # (B, T)
        
        # Expand to all neighbors
        t2b_dx = tgt_ball_dx.unsqueeze(-1).expand(-1, -1, K)  # (B, T, K)
        t2b_dy = tgt_ball_dy.unsqueeze(-1).expand(-1, -1, K)  # (B, T, K)
        t2b_dist = tgt_ball_dist.unsqueeze(-1).expand(-1, -1, K)  # (B, T, K)
        
        # Combine edge attributes [dx, dy, dvx, dvy, dist, same_team, t2b_dx, t2b_dy, t2b_dist]
        edge = torch.stack([
            dx, dy, dvx, dvy, dist, same_team,
            t2b_dx, t2b_dy, t2b_dist
        ], dim=-1)  # (B, T, K, 9)
        
        return edge

    def forward(self, tgt=None, nbr=None, edge=None, role=None,
                features=None, sides=None):
        """
        Forward pass supporting two input modes.
        
        Unified mode (use_unified_input=True):
            features: (B, T, N, D) - D=101 (99 standardized + 2 raw x,y)
            sides: (B, T, N) - team/side information
        
        Separated mode (use_unified_input=False):
            tgt: (B, T, Ft)
            nbr: (B, T, K, Fn)
            edge: (B, T, K, Fe)
        """
        if self.use_unified_input and features is not None:
            # Unified mode: extract from features
            B, T, N, D = features.shape
            K = N - 1  # neighbor count
            
            # Extract raw coordinates (last 2 dimensions)
            tgt_pos = features[:, :, 0, -2:]  # (B, T, 2)
            nbr_pos = features[:, :, 1:, -2:]  # (B, T, K, 2)
            
            # Extract features (first 99 dimensions, excluding raw coordinates)
            tgt = features[:, :, 0, :-2]  # (B, T, 99)
            nbr = features[:, :, 1:, :-2]  # (B, T, K, 99)
            
            # Compute edge attributes
            edge = self._compute_edge_attrs(tgt_pos, nbr_pos, features, sides)  # (B, T, K, 9)
        else:
            # Separated mode: use provided tgt, nbr, edge directly
            # This mode is for compatibility with original notebook format
            if tgt is None or nbr is None or edge is None:
                raise ValueError(
                    "In separated mode, tgt, nbr, and edge must be provided. "
                    "Or use unified mode with features and sides."
                )
        
        # Original processing logic
        spatial_out = self.spatial_agg(tgt, nbr, edge)  # (B,T,D)
        temporal_feats = self.temporal_head.encode_sequence(spatial_out)  # (B,T,D)
        fused = self.fusion(temporal_feats, spatial_out)  # (B,T,D)

        last_feat = fused[:, -1, :]  # (B,D)

        dx_steps = self.x(last_feat)   # (B, horizon) - predicted step displacements
        dx = torch.cumsum(dx_steps, dim=1)  # (B, horizon) - cumulative displacements

        dy_steps = self.y(last_feat)   # (B, horizon) - predicted step displacements
        dy = torch.cumsum(dy_steps, dim=1)  # (B, horizon) - cumulative displacements

        return dx, dy  # both (B, horizon) - cumulative displacements from last input frame