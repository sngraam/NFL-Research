import numpy as np
import pandas as pd
from tqdm.auto import tqdm

class FeatureBuilderB:
    def __init__(self, cfg):
        self.cfg = cfg
        # Define the comprehensive list of features for target and neighbors
        self.tgt_cols = ['x','y','velocity_x','velocity_y','s','a','is_offense',
                'is_defense','is_receiver','is_coverage','ball_dx','ball_dy','bmi','player_weight',
                'ball_land_x','ball_land_y',
                'jerk_x','jerk_y','kinetic_energy','accel_x','accel_y','momentum_x','momentum_y',
                'momentum_change_norm_x','momentum_change_norm_y','velocity_x_delta','velocity_y_delta',
                'max_play_duration','progress_ratio','velocity_x_progress','velocity_y_progress','expected_x_at_ball',
                'expected_y_at_ball','ball_direction_x','ball_direction_y','dist_to_ball','closing_speed_ball',
                'ball_closing_rate','ke_change', 'heading_unit_x', 'heading_unit_y', 'heading_dot_ball', 'heading_cross_ball'
        ]
        self.nbr_cols = self.tgt_cols

    def height_to_feet(self, height_str):
        try:
            ft, inches = map(int, str(height_str).split('-'))
            return ft + inches/12
        except:
            return 6.0
    

    def add_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = df.sort_values(['game_id','play_id','nfl_id','frame_id'])
        gcols = ['game_id','play_id','nfl_id']
        # mark player_to_predict if present, else default 0
        if 'player_to_predict' not in df.columns:
            df['player_to_predict'] = 0
        # body/kinematics
        df['player_height_feet'] = df['player_height'].apply(self.height_to_feet)
        parts = df['player_height'].astype(str).str.split('-', expand=True)
        with np.errstate(invalid='ignore'):
            df['height_inches'] = pd.to_numeric(parts[0], errors='coerce')*12 + pd.to_numeric(parts[1], errors='coerce')
        df['bmi'] = (df['player_weight'] / (df['height_inches']**2 + 1e-6)) * 703
        # velocities
        dir_rad = np.deg2rad(df['dir'].fillna(0))
        df['velocity_x'] = df['s'] * np.sin(dir_rad)
        df['velocity_y'] = df['s'] * np.cos(dir_rad)
        df['accel_x'] = df['a'] * np.cos(dir_rad)
        df['accel_y'] = df['a'] * np.sin(dir_rad)
        # role flags
        df['is_offense'] = (df['player_side']=='Offense').astype(np.int8)
        df['is_defense'] = (df['player_side']=='Defense').astype(np.int8)
        df['is_receiver'] = (df['player_role']=='Targeted Receiver').astype(np.int8)
        df['is_coverage'] = (df['player_role']=='Defensive Coverage').astype(np.int8)
        # ball deltas
        # momentum features
        df['momentum_x'] = df['velocity_x'] * df['player_weight']
        df['momentum_y'] = df['velocity_y'] * df['player_weight']
        # kinetic_energy
        df['speed_squared'] = df['s'] ** 2
        df['kinetic_energy'] = 0.5 * df['player_weight'] * (df['s'] ** 2) / 32.174  # converting weight to mass in slugs
        # jerk features
        df['jerk_x'] = df.groupby(['game_id','play_id','nfl_id'])['accel_x'].diff().fillna(0)
        df['jerk_y'] = df.groupby(['game_id','play_id','nfl_id'])['accel_y'].diff().fillna(0)
        # delta
        df['momentum_change_x'] = df.groupby(gcols)['momentum_x'].diff()
        df['momentum_change_y'] = df.groupby(gcols)['momentum_y'].diff()
        df['momentum_change_norm_x'] = df['momentum_change_x'] / (df['player_weight'] + 1e-8)
        df['momentum_change_norm_y'] = df['momentum_change_y'] / (df['player_weight'] + 1e-8)
        df['velocity_y_delta'] = df.groupby(gcols)['velocity_y'].diff()
        df['velocity_x_delta'] = df.groupby(gcols)['velocity_x'].diff()
        df['ke_change'] = df.groupby(gcols)['kinetic_energy'].diff()
        # progress
        max_frames = df['num_frames_output']
        df['max_play_duration'] = max_frames / 10.0
        df['frame_time'] = df['frame_id'] / 10.0
        df['progress_ratio'] = df['frame_id'] / np.maximum(max_frames, 1)
        df['velocity_x_progress'] = df['velocity_x'] * df['progress_ratio']
        df['velocity_y_progress'] = df['velocity_y'] * df['progress_ratio']
        df['expected_x_at_ball'] = df['x'] + df['velocity_x'] * df['frame_time']
        df['expected_y_at_ball'] = df['y'] + df['velocity_y'] * df['frame_time']
        if 'ball_land_x' in df.columns:
            dx = df['ball_land_x'] - df['x']
            dy = df['ball_land_y'] - df['y']
            df['ball_dx'] = dx
            df['ball_dy'] = dy
            df['dist_to_ball'] = np.sqrt(dx*dx + dy*dy)
            df['ball_direction_x'] = dx / (df['dist_to_ball'] + 1e-8)
            df['ball_direction_y'] = dy / (df['dist_to_ball'] + 1e-8)
        df['closing_speed_ball'] = (
                df['velocity_x'] * df['ball_direction_x'] +
                df['velocity_y'] * df['ball_direction_y']
            )
        df['ball_closing_rate'] = df['closing_speed_ball']
        df['ball_closing_rate'] = df.groupby(gcols)['closing_speed_ball'].diff()
        # NEW: unit heading and alignment w.r.t. ball direction
        # unit heading from velocity (safe-normalized)
        eps = 1e-6
        sp = (df['s'].fillna(0).abs() + eps)
        df['heading_unit_x'] = df['velocity_x'] / sp
        df['heading_unit_y'] = df['velocity_y'] / sp
        # alignment to ball direction (already unit)
        bx = df['ball_direction_x'].fillna(0)
        by = df['ball_direction_y'].fillna(0)
        df['heading_dot_ball'] = df['heading_unit_x'] * bx + df['heading_unit_y'] * by      # in [-1,1]
        df['heading_cross_ball'] = df['heading_unit_x'] * by - df['heading_unit_y'] * bx    # signed perpendicular

        return df




    def _knn_indices(self, px, py, others_xy, k=6, radius=30.0):
        # others_xy: (M,2)
        if len(others_xy)==0:
            return np.array([], dtype=int), np.array([], dtype=float)
        
        d = np.sqrt((others_xy[:,0]-px)**2 + (others_xy[:,1]-py)**2)
        idx = np.argsort(d)
        
        if radius is not None:
            idx = idx[d[idx] <= radius]
        
        return idx[:k], d[idx[:k]]

    def build_gnn_sequences(self, input_df: pd.DataFrame, test_template: pd.DataFrame):
        """Constructs the graph sequences for all specified players."""

        src = self.add_basic_features(input_df.copy())
        
        frame_cols_to_cache = list(set(['nfl_id', 'x', 'y', 'velocity_x', 'velocity_y', 'player_side'] + self.tgt_cols))
        by_frame = src.groupby(['game_id','play_id','frame_id'])
        frames_cache = {k: g[frame_cols_to_cache].reset_index(drop=True) for k, g in by_frame}
        
        # Define the unique players for whom to build sequences
        keys = test_template[['game_id','play_id','nfl_id']].drop_duplicates().values
        
        tgt_feat_list, nbr_feat_list, edge_attr_list, seq_ids = [], [], [], []
        
        for gid, pid, nid in keys:
            gdf = src[(src.game_id==gid)&(src.play_id==pid)&(src.nfl_id==nid)].sort_values('frame_id')
            if len(gdf)==0: continue
            
            # Get the last WINDOW_SIZE frames, padding if necessary
            win = gdf.tail(self.cfg.WINDOW_SIZE)
            if len(win) < self.cfg.WINDOW_SIZE:
                pad = pd.concat([win.iloc[[0]]]* (self.cfg.WINDOW_SIZE-len(win)))
                win = pd.concat([pad, win])
            
            T, K, F_tgt, F_edge = self.cfg.WINDOW_SIZE, self.cfg.K_NEIGH, len(self.tgt_cols), 9
            tgt_feats = np.zeros((T, F_tgt), dtype=np.float32)
            nbr_feats = np.zeros((T, K, F_tgt), dtype=np.float32)
            edge_attrs = np.zeros((T, K, F_edge), dtype=np.float32)

            for t, row in enumerate(win.itertuples()):
                fkey = (gid, pid, row.frame_id)
                pool = frames_cache.get(fkey)
                
                # Target features
                tgt_feats[t,:] = [getattr(row, c, 0.0) for c in self.tgt_cols]
                
                if pool is None or len(pool) <= 1: continue
                
                # Find neighbors
                others = pool[pool['nfl_id'] != nid]
                idx, dists = self._knn_indices(row.x, row.y, others[['x','y']].values, K, self.cfg.RADIUS)
                sel = others.iloc[idx]
                n_sel = len(sel)
                
                # Neighbor features
                nbr_feats[t, :n_sel, :] = sel[self.nbr_cols].values
                
                # Edge attributes
                ea = np.stack([
                    sel['x'].values - row.x,
                    sel['y'].values - row.y,
                    sel['velocity_x'].values - row.velocity_x,
                    sel['velocity_y'].values - row.velocity_y,
                    dists,
                    (sel['player_side'].values == row.player_side).astype(float),
                    np.full(n_sel, getattr(row, 'ball_dx', 0.0)),
                    np.full(n_sel, getattr(row, 'ball_dy', 0.0)),
                    np.full(n_sel, getattr(row, 'dist_to_ball', 0.0))
                ], axis=-1)
                edge_attrs[t, :n_sel, :] = ea
                
            tgt_feat_list.append(tgt_feats)
            nbr_feat_list.append(nbr_feats)
            edge_attr_list.append(edge_attrs)
            seq_ids.append({'game_id': gid, 'play_id': pid, 'nfl_id': nid})
            
        return tgt_feat_list, nbr_feat_list, edge_attr_list, seq_ids


    def _knn_indices(self, px, py, others_xy, k=6, radius=30.0):
        # others_xy: (M,2)
        if len(others_xy)==0:
            return np.array([], dtype=int), np.array([], dtype=float)
        
        d = np.sqrt((others_xy[:,0]-px)**2 + (others_xy[:,1]-py)**2)
        idx = np.argsort(d)
        
        if radius is not None:
            idx = idx[d[idx] <= radius]
        
        return idx[:k], d[idx[:k]]

    def build_gnn_sequences(self, input_df: pd.DataFrame, test_template: pd.DataFrame):
        """Constructs the graph sequences for all specified players."""
       
        src = self.add_basic_features(input_df.copy())
        

        frame_cols_to_cache = list(set(['nfl_id', 'x', 'y', 'velocity_x', 'velocity_y', 'player_side'] + self.tgt_cols))
        by_frame = src.groupby(['game_id','play_id','frame_id'])
        frames_cache = {k: g[frame_cols_to_cache].reset_index(drop=True) for k, g in by_frame}
        
        # Define the unique players for whom to build sequences
        keys = test_template[['game_id','play_id','nfl_id']].drop_duplicates().values
        
        tgt_feat_list, nbr_feat_list, edge_attr_list, seq_ids = [], [], [], []
        
       
        for gid, pid, nid in keys:
            gdf = src[(src.game_id==gid)&(src.play_id==pid)&(src.nfl_id==nid)].sort_values('frame_id')
            if len(gdf)==0: continue
            
            # Get the last WINDOW_SIZE frames, padding if necessary
            win = gdf.tail(self.cfg.WINDOW_SIZE)
            if len(win) < self.cfg.WINDOW_SIZE:
                pad = pd.concat([win.iloc[[0]]]* (self.cfg.WINDOW_SIZE-len(win)))
                win = pd.concat([pad, win])
            
            T, K, F_tgt, F_edge = self.cfg.WINDOW_SIZE, self.cfg.K_NEIGH, len(self.tgt_cols), 9
            tgt_feats = np.zeros((T, F_tgt), dtype=np.float32)
            nbr_feats = np.zeros((T, K, F_tgt), dtype=np.float32)
            edge_attrs = np.zeros((T, K, F_edge), dtype=np.float32)

            for t, row in enumerate(win.itertuples()):
                fkey = (gid, pid, row.frame_id)
                pool = frames_cache.get(fkey)
                
                # Target features
                tgt_feats[t,:] = [getattr(row, c, 0.0) for c in self.tgt_cols]
                
                if pool is None or len(pool) <= 1: continue
                
                # Find neighbors
                others = pool[pool['nfl_id'] != nid]
                idx, dists = self._knn_indices(row.x, row.y, others[['x','y']].values, K, self.cfg.RADIUS)
                sel = others.iloc[idx]
                n_sel = len(sel)
                
                # Neighbor features
                nbr_feats[t, :n_sel, :] = sel[self.nbr_cols].values
                
                # Edge attributes
                ea = np.stack([
                    sel['x'].values - row.x,
                    sel['y'].values - row.y,
                    sel['velocity_x'].values - row.velocity_x,
                    sel['velocity_y'].values - row.velocity_y,
                    dists,
                    (sel['player_side'].values == row.player_side).astype(float),
                    np.full(n_sel, getattr(row, 'ball_dx', 0.0)),
                    np.full(n_sel, getattr(row, 'ball_dy', 0.0)),
                    np.full(n_sel, getattr(row, 'dist_to_ball', 0.0))
                ], axis=-1)
                edge_attrs[t, :n_sel, :] = ea
                
            tgt_feat_list.append(tgt_feats)
            nbr_feat_list.append(nbr_feats)
            edge_attr_list.append(edge_attrs)
            seq_ids.append({'game_id': gid, 'play_id': pid, 'nfl_id': nid})
            
        return tgt_feat_list, nbr_feat_list, edge_attr_list, seq_ids