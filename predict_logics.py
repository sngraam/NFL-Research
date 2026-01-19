import os
import gc
import pickle
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

import torch
import torch.nn as nn
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass
import math
import warnings

from src.nn.gnn import MyGraphModel
from src.nn.role import SpatioTemporalTransformer as DCTransformer
from src.nn.model import SpatioTemporalTransformer
from src.nn.newtet import NEWTET
from src.nn.tgnn import TGNN
from src.nn.tet import TET
from src.nn.tangmodel import STModel

from src.feature.featured import FeatureBuilderD
from src.feature.featurea import FeatureExtractorA, FeatureExtractorANEW
from src.feature.featureb import FeatureBuilderB
from src.feature.featurec import FeatureExtractorC

warnings.filterwarnings('ignore')


## Predict Logics
@dataclass
class Scalers:
    tgt: StandardScaler; nbr: StandardScaler; edge: StandardScaler

class PredictorA:
    def __init__(self, cfg):
        self.cfg = cfg
        self.feature_extractor = FeatureExtractorANEW()
        self.feature_cols = joblib.load(self.cfg.FEATURE_COLS_PATH)
        self.x_idx = self.feature_cols.index('x')
        self.y_idx = self.feature_cols.index('y')
        self.models = []
        self.scalers = []
        
        for fold in range(1, self.cfg.N_FOLDS + 1):
            scaler = joblib.load(self.cfg.MODEL_DIR / f"st_scaler_fold{fold}.pkl")
            self.scalers.append(scaler)
            model = SpatioTemporalTransformer(
                input_dim=len(self.feature_cols), hidden_dim=self.cfg.HIDDEN_DIM,
                horizon=self.cfg.MAX_FUTURE_HORIZON
            )
            model_path = self.cfg.MODEL_DIR / f"st_transformer_fold{fold}.pth"
            model.load_state_dict(torch.load(model_path, map_location=self.cfg.DEVICE))
            model.to(self.cfg.DEVICE)
            model.eval()
            self.models.append(model)
        
        print(f"PredictorA initialized with {len(self.models)} models.")

    def prepare_data(self, input_df: pd.DataFrame):
        play_df = input_df.sort_values(['nfl_id', 'frame_id'])
        nfl_ids_in_play = sorted(play_df['nfl_id'].unique())
        
        player_map = {nfl_id: i for i, nfl_id in enumerate(nfl_ids_in_play)}
        input_tensor_np = np.zeros((self.cfg.WINDOW_SIZE, self.cfg.MAX_PLAYERS, len(self.feature_cols)), dtype=np.float32)
        input_window_df = play_df.groupby('nfl_id').tail(self.cfg.WINDOW_SIZE)
        
        feature_data = input_window_df[self.feature_cols].values
        relative_frame_ids = input_window_df.groupby('nfl_id').cumcount()
        
        player_indices = input_window_df['nfl_id'].map(player_map)
        start_frame_indices = self.cfg.WINDOW_SIZE - (input_window_df.groupby('nfl_id')['nfl_id'].transform('count') - relative_frame_ids)
        input_tensor_np[start_frame_indices, player_indices] = feature_data
        
        return np.stack([input_tensor_np]), list(nfl_ids_in_play)

    def post_process(self, preds_abs, initial_pos):
        dt, max_dist = 0.1, self.cfg.MAX_SPEED * 0.1
        processed_preds = preds_abs.copy()
        for p_idx in range(processed_preds.shape[2]):
            if np.abs(initial_pos[0, p_idx, :]).sum() < 1e-6: continue
            last_pos = initial_pos[0, p_idx, :]
            
            for frame_idx in range(processed_preds.shape[1]):
                current_pos = processed_preds[0, frame_idx, p_idx, :]
                dist = np.linalg.norm(current_pos - last_pos)
                if dist > max_dist:
                    direction = (current_pos - last_pos) / (dist + 1e-6)
                    processed_preds[0, frame_idx, p_idx, :] = last_pos + direction * max_dist
                last_pos = processed_preds[0, frame_idx, p_idx, :]
            
            if processed_preds.shape[1] > self.cfg.SMOOTHING_WINDOW:
                window = min(self.cfg.SMOOTHING_WINDOW, processed_preds.shape[1])
                if window % 2 == 0: window -= 1
                processed_preds[0, :, p_idx, 0] = savgol_filter(processed_preds[0, :, p_idx, 0], window, self.cfg.SMOOTHING_POLY)
                processed_preds[0, :, p_idx, 1] = savgol_filter(processed_preds[0, :, p_idx, 1], window, self.cfg.SMOOTHING_POLY)
        
        processed_preds[..., 0] = np.clip(processed_preds[..., 0], 0, 120)
        processed_preds[..., 1] = np.clip(processed_preds[..., 1], 0, 53.3)
        
        return processed_preds

    def predict(self, test_df, test_input_df):
        featured_df = self.feature_extractor.extract_features(test_input_df)
        X_play, ordered_nfl_ids = self.prepare_data(featured_df)
        player_map = {nfl_id: i for i, nfl_id in enumerate(ordered_nfl_ids)}
        
        with torch.no_grad():
            coords_tensor = torch.tensor(X_play[:, :, :, [self.x_idx, self.y_idx]], dtype=torch.float32).to(self.cfg.DEVICE)
            last_frame_features = X_play[:, CONFIG_A.WINDOW_SIZE - 1, :, :]
            initial_pos_np = last_frame_features[:, :, [self.x_idx, self.y_idx]]
            initial_pos_tensor = torch.tensor(initial_pos_np, dtype=torch.float32).to(self.cfg.DEVICE)
            fold_predictions = []
            for i in range(self.cfg.N_FOLDS):
                model, scaler = self.models[i], self.scalers[i]
                s, p, f = X_play.shape[1], X_play.shape[2], X_play.shape[3]
                X_play_scaled = scaler.transform(X_play.reshape(-1, f)).reshape(1, s, p, f)
                X_play_tensor = torch.tensor(X_play_scaled, dtype=torch.float32).to(self.cfg.DEVICE)
                pred_delta = model(X_play_tensor, coords_tensor)
                pred_abs = pred_delta + initial_pos_tensor.unsqueeze(1)
                fold_predictions.append(pred_abs.cpu().numpy())
            ensembled_preds = np.mean(np.stack(fold_predictions), axis=0)
        
        final_preds = self.post_process(ensembled_preds, initial_pos_np)
        
        predictions = []
        for _, row in test_df.iterrows():
            nfl_id, frame_id = row['nfl_id'], row['frame_id']
            if nfl_id in player_map:
                player_idx, frame_idx = player_map[nfl_id], frame_id - 1
                pred_x, pred_y = final_preds[0, frame_idx, player_idx, 0], final_preds[0, frame_idx, player_idx, 1]
                predictions.append({'x': pred_x, 'y': pred_y})
            else:
                predictions.append({'x': 0.0, 'y': 0.0})
        
        return pd.DataFrame(predictions)

class PredictorAOLD(PredictorA):
    def __init__(self, cfg):
        self.cfg = cfg
        self.feature_extractor = FeatureExtractorA()
        self.feature_cols = joblib.load(self.cfg.FEATURE_COLS_PATH)
        self.x_idx = self.feature_cols.index('x')
        self.y_idx = self.feature_cols.index('y')
        self.models = []
        self.scalers = []
        
        for fold in range(1, self.cfg.N_FOLDS + 1):
            scaler = joblib.load(self.cfg.MODEL_DIR / f"st_scaler_fold{fold}.pkl")
            self.scalers.append(scaler)
            model = SpatioTemporalTransformer(
                input_dim=len(self.feature_cols), hidden_dim=self.cfg.HIDDEN_DIM,
                horizon=self.cfg.MAX_FUTURE_HORIZON
            )
            model_path = self.cfg.MODEL_DIR / f"st_transformer_fold{fold}.pth"
            model.load_state_dict(torch.load(model_path, map_location=self.cfg.DEVICE))
            model.to(self.cfg.DEVICE)
            model.eval()
            self.models.append(model)
        
        print(f"PredictorA initialized with {len(self.models)} models.")

class PredictorB:
    def __init__(self, cfg):
        self.cfg = cfg
        self.feature_builder = FeatureBuilderB(cfg)
        self.folds = []
        for f in range(1, cfg.N_FOLDS + 1):
            save_dir = os.path.join(cfg.PRETRAIN_DIR, f'fold_{f}')
            if not os.path.exists(save_dir):
                print(f"Warning: Fold directory not found, skipping: {save_dir}")
                continue
                
            meta = joblib.load(os.path.join(save_dir, "meta.pkl"))
            scalers = joblib.load(os.path.join(save_dir, "scalers.pkl"))

            model = MyGraphModel(
                Ft=meta['Ft'],
                Fn=meta['Fn'],
                Fe=meta['Fe'],
                horizon=meta['horizon'],
                d_model=meta['d_model'],
                dropout=meta['dropout'],
                tcn_blocks=meta['tcn_blocks'],
                tcn_kernel=meta['tcn_kernel'],
                negative_slope=meta.get('negative_slope', 0.1),
                window_size=meta.get('window_size', None)
            )

            model.load_state_dict(torch.load(os.path.join(save_dir, "model_best.pth"), map_location=cfg.DEVICE))
            model.to(cfg.DEVICE).eval()
            self.folds.append((model, scalers, meta))
            
        print(f"PredictorB initialized with {len(self.folds)} models.")

    def transform_with_scalers(self, tgt_list, nbr_list, edge_list, scalers: Scalers):
        T, K, Ft, Fn, Fe = tgt_list[0].shape[0], nbr_list[0].shape[1], tgt_list[0].shape[-1], nbr_list[0].shape[-1], edge_list[0].shape[-1]
        
        def _tf(arr_list, scaler, shape):
            return [scaler.transform(np.nan_to_num(a.reshape(-1, a.shape[-1]))).reshape(shape) for a in arr_list]
        
        return _tf(tgt_list, scalers.tgt, (T, Ft)), _tf(nbr_list, scalers.nbr, (T, K, Fn)), _tf(edge_list, scalers.edge, (T, K, Fe))
    
    def transform_with_scalers_for_cross_attention(self, tgt_list, nbr_list, edge_list, scalers: Scalers):
        """
        Apply fitted scalers to target, neighbor, and edge feature lists
        while preserving padding (zero regions) for cross-attention models.
        """
        T = tgt_list[0].shape[0]
        K = nbr_list[0].shape[1]
        Ft = tgt_list[0].shape[-1]
        Fn = nbr_list[0].shape[-1]
        Fe = edge_list[0].shape[-1]

        out_t, out_n, out_e = [], [], []

        for t_arr, n_arr, e_arr in zip(tgt_list, nbr_list, edge_list):
            # Detect padded (zero) neighbors and edges before scaling
            pad_n_mask = (np.abs(n_arr).sum(axis=-1) == 0)   # shape (T, K)
            pad_e_mask = (np.abs(e_arr).sum(axis=-1) == 0)   # shape (T, K)

            
            t_scaled = np.nan_to_num(t_arr.reshape(-1, Ft)).astype(np.float32)
            t_scaled = scalers.tgt.transform(t_scaled).reshape(T, Ft).astype(np.float32)

            
            n_scaled = np.nan_to_num(n_arr.reshape(-1, Fn)).astype(np.float32)
            n_scaled = scalers.nbr.transform(n_scaled).reshape(T, K, Fn).astype(np.float32)

           
            e_scaled = np.nan_to_num(e_arr.reshape(-1, Fe)).astype(np.float32)
            e_scaled = scalers.edge.transform(e_scaled).reshape(T, K, Fe).astype(np.float32)

            # Restore exact zeros where padding was detected
            n_scaled[pad_n_mask] = 0.0
            e_scaled[pad_e_mask] = 0.0

            # Append
            out_t.append(t_scaled)
            out_n.append(n_scaled)
            out_e.append(e_scaled)

        return out_t, out_n, out_e

    @torch.no_grad()
    def _predict_batch(self, tgt_list, nbr_list, edge_list):
        if not tgt_list: 
            return np.zeros((0, 1, 2))
        
        preds = []
        for model, scalers, meta in self.folds:
            tgt_tf, nbr_tf, edge_tf = self.transform_with_scalers_for_cross_attention(tgt_list, nbr_list, edge_list, scalers)
            tgt_t, nbr_t, edge_t = [torch.from_numpy(np.stack(d)).to(self.cfg.DEVICE, non_blocking=True).float() for d in [tgt_tf, nbr_tf, edge_tf]]
            pdx, pdy = model(tgt_t, nbr_t, edge_t)
            preds.append(torch.stack([pdx, pdy], dim=-1).cpu().numpy())
        
        return np.mean(preds, axis=0)

    def predict(self, test_df, test_input_df):
        
        batch_sorted = test_df.sort_values(["game_id", "play_id", "nfl_id", "frame_id"]).copy()
        batch_sorted["rank_t"] = batch_sorted.groupby(["game_id", "play_id", "nfl_id"]).cumcount()
        
        rank_map = batch_sorted[["game_id", "play_id", "nfl_id", "frame_id", "rank_t"]]
        tgt_list, nbr_list, edge_list, seq_ids = self.feature_builder.build_gnn_sequences(test_input_df, test_df)
        preds = self._predict_batch(tgt_list, nbr_list, edge_list)
        
        if preds.shape[0] == 0: # Handle case with no valid sequences
            return pd.DataFrame({'x': [60.0]*len(test_df), 'y': [26.65]*len(test_df)})
        
        H = preds.shape[1]
        
        last_obs = test_input_df.sort_values("frame_id").groupby(["game_id", "play_id", "nfl_id"], as_index=False).last()
        last_map = {(r.game_id, r.play_id, r.nfl_id): (r.x, r.y) for _, r in last_obs.iterrows()}
        
        id_to_idx = {(d["game_id"], d["play_id"], d["nfl_id"]): i for i, d in enumerate(seq_ids)}
        test_merged = test_df.merge(rank_map, on=["game_id", "play_id", "nfl_id", "frame_id"], how="left")
        out_x, out_y = np.zeros(len(test_df)), np.zeros(len(test_df))
        
        for i, row in test_merged.iterrows():
            key = (row.game_id, row.play_id, row.nfl_id)
            rk = int(row.get("rank_t", 0))
            if key in id_to_idx and key in last_map:
                si, (lx, ly) = id_to_idx[key], last_map[key]
                dx, dy = preds[si, min(rk, H - 1), 0], preds[si, min(rk, H - 1), 1]
                px, py = np.clip(lx + dx, self.cfg.FIELD_X_MIN, self.cfg.FIELD_X_MAX), np.clip(ly + dy, self.cfg.FIELD_Y_MIN, self.cfg.FIELD_Y_MAX)
            else: px, py = 60.0, 26.65
            out_x[i], out_y[i] = px, py
        
        return pd.DataFrame({"x": out_x, "y": out_y})

class PredictorC:
    def __init__(self, cfg):
        self.cfg = cfg
        self.feature_extractor = FeatureExtractorC()
        self.feature_cols = joblib.load(self.cfg.FEATURE_COLS_PATH)
        self.role_map = joblib.load(self.cfg.ROLE_MAP_PATH)
        self.num_roles = len(self.role_map)
        
        self.x_idx = self.feature_cols.index('x')
        self.y_idx = self.feature_cols.index('y')
        self.vx_idx = self.feature_cols.index('velocity_x')
        self.vy_idx = self.feature_cols.index('velocity_y')
        self.kinematics_cols = [self.x_idx, self.y_idx, self.vx_idx, self.vy_idx]

        self.models = []
        self.scalers = []
        
        for fold in range(1, self.cfg.N_FOLDS + 1):
            scaler = joblib.load(self.cfg.MODEL_DIR / f"st_scaler_fold{fold}.pkl")
            self.scalers.append(scaler)
            
            model = DCTransformer(
                input_dim=len(self.feature_cols),
                hidden_dim=self.cfg.HIDDEN_DIM,
                horizon=self.cfg.MAX_FUTURE_HORIZON,
                num_roles=self.num_roles,
                n_layers=self.cfg.N_LAYERS,
                n_heads=self.cfg.N_HEADS,
                dropout=self.cfg.DROPOUT,
                window_size=self.cfg.WINDOW_SIZE,
                role_embed_dim=self.cfg.ROLE_EMBED_DIM
            )
           
            
            model_path = self.cfg.MODEL_DIR / f"st_transformer_fold{fold}.pth"
            model.load_state_dict(torch.load(model_path, map_location=self.cfg.DEVICE))
            model.to(self.cfg.DEVICE).eval()
            self.models.append(model)
        print(f"PredictorC initialized with {len(self.models)} models.")

    def prepare_data_for_c(self, input_df: pd.DataFrame):
        play_df = input_df.sort_values(['nfl_id', 'frame_id'])
        nfl_ids_in_play = sorted(play_df['nfl_id'].unique())
        player_map = {nfl_id: i for i, nfl_id in enumerate(nfl_ids_in_play)}
        
        input_tensor_np = np.zeros((self.cfg.WINDOW_SIZE, self.cfg.MAX_PLAYERS, len(self.feature_cols)), dtype=np.float32)
        kinematics_tensor_np = np.zeros((self.cfg.WINDOW_SIZE, self.cfg.MAX_PLAYERS, 4), dtype=np.float32)
        role_tensor_np = np.zeros((self.cfg.WINDOW_SIZE, self.cfg.MAX_PLAYERS), dtype=np.int64)
        
        input_window_df = play_df.groupby('nfl_id').tail(self.cfg.WINDOW_SIZE)
        if input_window_df.empty:
            return (np.stack([input_tensor_np]), np.stack([kinematics_tensor_np]), np.stack([role_tensor_np]), list(nfl_ids_in_play))

        relative_frame_ids = input_window_df.groupby('nfl_id').cumcount()
        player_indices = input_window_df['nfl_id'].map(player_map).values
        frames_per_player = input_window_df.groupby('nfl_id')['nfl_id'].transform('count')
        start_frame_indices = self.cfg.WINDOW_SIZE - (frames_per_player - relative_frame_ids)
        
        feature_data = input_window_df[self.feature_cols].values
        kinematics_data = input_window_df[['x', 'y', 'velocity_x', 'velocity_y']].values
        role_data = input_window_df['role_code'].values

        input_tensor_np[start_frame_indices, player_indices] = feature_data
        kinematics_tensor_np[start_frame_indices, player_indices] = kinematics_data
        role_tensor_np[start_frame_indices, player_indices] = role_data
        
        return (np.stack([input_tensor_np]), np.stack([kinematics_tensor_np]), np.stack([role_tensor_np]), list(nfl_ids_in_play))
    
    post_process = PredictorA.post_process

    def predict(self, test_df, test_input_df):
        featured_df = self.feature_extractor.extract_features(test_input_df)
        featured_df['role_code'] = featured_df['player_role'].map(self.role_map).fillna(0).astype(int)
        
        X_play, kinematics_play, role_play, ordered_nfl_ids = self.prepare_data_for_c(featured_df)
        player_map = {nfl_id: i for i, nfl_id in enumerate(ordered_nfl_ids)}
        
        with torch.no_grad():
            last_frame_features = X_play[:, self.cfg.WINDOW_SIZE - 1, :, :]
            initial_pos_np = last_frame_features[:, :, [self.x_idx, self.y_idx]]
            initial_pos_tensor = torch.tensor(initial_pos_np, dtype=torch.float32).to(self.cfg.DEVICE)
            kinematics_tensor = torch.tensor(kinematics_play, dtype=torch.float32).to(self.cfg.DEVICE)
            role_tensor = torch.tensor(role_play, dtype=torch.long).to(self.cfg.DEVICE)
            
            fold_predictions = []
            for i in range(self.cfg.N_FOLDS):
                model, scaler = self.models[i], self.scalers[i]
                s, p, f = X_play.shape[1], X_play.shape[2], X_play.shape[3]
                X_play_scaled = scaler.transform(X_play.reshape(-1, f)).reshape(1, s, p, f)
                X_play_tensor = torch.tensor(X_play_scaled, dtype=torch.float32).to(self.cfg.DEVICE)
                
                pred_delta = model(X_play_tensor, kinematics_tensor, role_tensor)
                pred_abs = pred_delta + initial_pos_tensor.unsqueeze(1)
                fold_predictions.append(pred_abs.cpu().numpy())
                
            ensembled_preds = np.mean(np.stack(fold_predictions), axis=0)

        final_preds = self.post_process(ensembled_preds, initial_pos_np)
        
        predictions = []
        for _, row in test_df.iterrows():
            nfl_id, frame_id = row['nfl_id'], row['frame_id']
            if nfl_id in player_map:
                player_idx, frame_idx = player_map[nfl_id], frame_id - 1
                if 0 <= frame_idx < final_preds.shape[1]:
                    pred_x, pred_y = final_preds[0, frame_idx, player_idx, 0], final_preds[0, frame_idx, player_idx, 1]
                    predictions.append({'x': pred_x, 'y': pred_y})
                else:
                    predictions.append({'x': 0.0, 'y': 0.0})
            else:
                predictions.append({'x': 0.0, 'y': 0.0})
        
        return pd.DataFrame(predictions)


class PredictorD:
    def __init__(self, cfg):
        self.cfg = cfg
        # Pass cfg to feature builder
        self.feature_extractor = FeatureBuilderD(cfg)
        self.models = []
        self.scalers = []
        self._load_artifacts()

    def _load_artifacts(self):
        print(f"Loading models on {self.cfg.DEVICE}...")
        
        for fold in range(1, self.cfg.N_FOLDS + 1):
            # Adjust path logic based on how you upload datasets
            checkpoint_dir = self.cfg.CHECKPOINT_DIR / f"fold_{fold}"
            checkpoint_path = checkpoint_dir / "best_model_averaged.pt"
            scaler_path = checkpoint_dir / "scaler.pkl"

            if not checkpoint_path.exists():
                print(f"  Fold {fold}: Checkpoint not found at {checkpoint_path}, skipping")
                continue

            # 1. Load Model
            try:
                model = STModel(
                    input_dim=self.cfg.FEATURE_DIM,
                    horizon=self.cfg.MAX_FUTURE_HORIZON,
                    d_model=self.cfg.HIDDEN_DIM,
                    n_layers=self.cfg.TRANSFORMER_LAYERS,
                    n_heads=self.cfg.ATTENTION_HEADS,
                    d_ff=self.cfg.FFN_DIM,
                    dropout=self.cfg.DROPOUT,
                    attention_dropout=self.cfg.ATTENTION_DROPOUT
                ).to(self.cfg.DEVICE)
                
                state_dict = torch.load(checkpoint_path, map_location=self.cfg.DEVICE)
                model.load_state_dict(state_dict)
                model.eval()
                self.models.append(model)
            except Exception as e:
                print(f"Error loading model fold {fold}: {e}")
                continue

            # 2. Load Scaler
            try:
                if scaler_path.exists():
                    with open(scaler_path, 'rb') as f:
                        scaler = pickle.load(f)
                    self.scalers.append(scaler)
                else:
                    print(f"  Fold {fold}: Scaler not found, using None")
                    self.scalers.append(None)
            except Exception as e:
                print(f"Error loading scaler fold {fold}: {e}")
                self.scalers.append(None)

        print(f"  Successfully loaded {len(self.models)} folds")

    def predict(self, test_pd: pd.DataFrame, test_input_pd: pd.DataFrame) -> pd.DataFrame:
        """
        Main inference method for a batch of data.
        """

        # Patching config into global scope for featured.py if it relies on 'config' global
        import builtins
        builtins.config = self.cfg 
        
        # Preprocess input
        test_input_pd = self.feature_extractor.create_basic_features(test_input_pd)

        # 2. Build Sequences
        test_keys = test_pd[['game_id', 'play_id', 'nfl_id']].drop_duplicates()
        
        test_sequences = []
        test_seq_ids = [] # List of (game, play, nfl) tuples
        test_last_x = []
        test_last_y = []

        for _, row in test_keys.iterrows():
            # Call feature extractor method
            seq = self.feature_extractor.create_test_sequence_from_dataframe(
                test_input_pd,
                row['game_id'],
                row['play_id'],
                row['nfl_id']
            )

            if seq is not None:
                test_sequences.append(seq)
                test_seq_ids.append((row['game_id'], row['play_id'], row['nfl_id']))
                test_last_x.append(seq['last_x'])
                test_last_y.append(seq['last_y'])
        
        if not test_sequences:
            # Fallback if no valid sequences found (should rarely happen)
            return pd.DataFrame({'x': [0.0]*len(test_pd), 'y': [0.0]*len(test_pd)})

        # 3. Prepare Tensors
        test_last_x = np.array(test_last_x)
        test_last_y = np.array(test_last_y)
        
        masks = torch.stack([torch.from_numpy(s['mask']).bool() for s in test_sequences]).to(self.cfg.DEVICE)
        sides = torch.stack([torch.from_numpy(s['sides']).long() for s in test_sequences]).to(self.cfg.DEVICE)

        # 4. Ensemble Inference
        all_preds = []
        
        for model, scaler in zip(self.models, self.scalers):
            # Scale features per fold
            batch_features_list = []
            for seq in test_sequences:
                feat = seq['features'].copy() # (T, N, D)
                T, N, D = feat.shape
                
                feat_numeric = feat[:, :, :-2]
                feat_raw = feat[:, :, -2:]
                
                if scaler is not None:
                    # Flatten, scale, reshape
                    scaled = scaler.transform(feat_numeric.reshape(T*N, -1))
                    scaled = scaled.reshape(T, N, -1).astype(np.float32)
                else:
                    scaled = feat_numeric
                
                # Recombine
                feat_combined = np.concatenate([scaled, feat_raw], axis=-1)
                batch_features_list.append(feat_combined)
            
            # To Tensor
            features_tensor = torch.tensor(np.array(batch_features_list), dtype=torch.float32).to(self.cfg.DEVICE)
            
            with torch.no_grad():
                # preds: (N_samples, Horizon, 2)
                preds, _ = model(features_tensor, masks, sides)
                all_preds.append(preds.cpu().numpy())

        # Average predictions (N_samples, Horizon, 2)
        ens_preds = np.mean(all_preds, axis=0)

        # 5. Map Predictions back to requested DataFrame (Vectorized)
        # Create a lookup for sequence index
        seq_map = {key: i for i, key in enumerate(test_seq_ids)}
        
        # Arrays for result construction
        req_keys = list(zip(test_pd['game_id'], test_pd['play_id'], test_pd['nfl_id']))
        req_frames = test_pd['frame_id'].values - 1 # Convert 1-based to 0-based
        
        # Vectorized lookup indices
        seq_indices = [seq_map.get(k, -1) for k in req_keys]
        seq_indices = np.array(seq_indices)
        
        # Identify valid lookups
        valid_mask = seq_indices != -1
        
        # Initialize Output
        pred_x = np.zeros(len(test_pd))
        pred_y = np.zeros(len(test_pd))
        
        if valid_mask.any():
            valid_seq_idxs = seq_indices[valid_mask]
            valid_frame_idxs = req_frames[valid_mask]
            
            # Clamp frame indices to model horizon
            max_h = self.cfg.MAX_FUTURE_HORIZON - 1
            valid_frame_idxs = np.clip(valid_frame_idxs, 0, max_h)
            
            # Get Deltas
            deltas = ens_preds[valid_seq_idxs, valid_frame_idxs] # (N_valid, 2)
            
            # Add starting position
            starts_x = test_last_x[valid_seq_idxs]
            starts_y = test_last_y[valid_seq_idxs]
            
            pred_x[valid_mask] = starts_x + deltas[:, 0]
            pred_y[valid_mask] = starts_y + deltas[:, 1]

        # 6. Clip to Field
        pred_x = np.clip(pred_x, self.cfg.FIELD_X_MIN, self.cfg.FIELD_X_MAX)
        pred_y = np.clip(pred_y, self.cfg.FIELD_Y_MIN, self.cfg.FIELD_Y_MAX)
        
        return pd.DataFrame({'x': pred_x, 'y': pred_y})


class PredictorG:
    def __init__(self, cfg):
        self.cfg = cfg
        self.feature_extractor = FeatureBuilderD(cfg)
        self.models = []
        self.scalers = []
        self._load_artifacts()

    def _load_artifacts(self):
        print(f"Loading models on {self.cfg.DEVICE}...")
        
        for fold in range(1, self.cfg.N_FOLDS + 1):
            checkpoint_dir = self.cfg.CHECKPOINT_DIR / f"fold_{fold}"
            checkpoint_path = checkpoint_dir / "model_averaged.pt"
            scaler_path = checkpoint_dir / "scaler.pkl"

            if not checkpoint_path.exists():
                print(f"  Fold {fold}: Checkpoint not found at {checkpoint_path}, skipping")
                continue

            # 1. Load Model
            try:
                model = TGNN(
                    Ft=99, 
                    Fn=99,
                    Fe=9,
                    horizon=self.cfg.MAX_FUTURE_HORIZON,
                    d_model=192,
                    dropout=self.cfg.DROPOUT,
                    tcn_blocks=2,
                    tcn_kernel=4,
                    negative_slope=0.2,
                    use_unified_input=True,
                    cfg=self.cfg
                ).to(self.cfg.DEVICE)
                
                state_dict = torch.load(checkpoint_path, map_location=self.cfg.DEVICE)
                model.load_state_dict(state_dict)
                model.eval()
                self.models.append(model)
            except Exception as e:
                print(f"Error loading model fold {fold}: {e}")
                continue

            # 2. Load Scaler
            try:
                if scaler_path.exists():
                    with open(scaler_path, 'rb') as f:
                        scaler = pickle.load(f)
                    self.scalers.append(scaler)
                else:
                    print(f"  Fold {fold}: Scaler not found, using None")
                    self.scalers.append(None)
            except Exception as e:
                print(f"Error loading scaler fold {fold}: {e}")
                self.scalers.append(None)

        print(f"  Successfully loaded {len(self.models)} folds")

    def predict(self, test_pd: pd.DataFrame, test_input_pd: pd.DataFrame) -> pd.DataFrame:
        """
        Args:
            test_pd: DataFrame containing the target rows (game_id, play_id, nfl_id, frame_id)
            test_input_pd: DataFrame containing historical tracking data
        """
        
        # 1. Feature Engineering
        # Process the entire history batch once
        test_input_pd = self.feature_extractor.create_basic_features(test_input_pd)

        # 2. Prepare Sequences
        # Identify unique players we need to predict for this batch
        test_keys = test_pd[['game_id', 'play_id', 'nfl_id']].drop_duplicates()

        test_sequences = []
        test_seq_ids = []
        
        # Store last known positions to add deltas later
        # Key: (game_id, play_id, nfl_id) -> (last_x, last_y)
        last_pos_map = {} 

        for _, row in test_keys.iterrows():
            seq = self.feature_extractor.create_test_sequence_from_dataframe(
                test_input_pd,
                row['game_id'],
                row['play_id'],
                row['nfl_id']
            )

            if seq is not None:
                test_sequences.append(seq)
                key = (row['game_id'], row['play_id'], row['nfl_id'])
                test_seq_ids.append(key)
                last_pos_map[key] = (seq['last_x'], seq['last_y'])
        
        # If no valid sequences found (should rarely happen in valid data), return zeros
        if not test_sequences:
            return pd.DataFrame({'x': [0.0]*len(test_pd), 'y': [0.0]*len(test_pd)})

        # 3. Batch Tensor Preparation
        # Prepare masks and sides (shared across folds)
        masks_list = [torch.from_numpy(s['mask']).bool() for s in test_sequences]
        sides_list = [torch.from_numpy(s['sides']).long() for s in test_sequences]
        
        masks = torch.stack(masks_list).to(self.cfg.DEVICE)
        sides = torch.stack(sides_list).to(self.cfg.DEVICE)

        # 4. Inference Ensemble
        all_preds = []

        for fold, (model, scaler) in enumerate(zip(self.models, self.scalers), 1):
            # Scale features specifically for this fold
            test_sequences_scaled = []
            for seq in test_sequences:
                feat = seq['features'].copy()  # (T, N, D=101)
                T, N, D = feat.shape

                # Split standardized features (99) and raw coords (2)
                feat_to_scale = feat[:, :, :-2] 
                raw_coords = feat[:, :, -2:]

                if scaler is not None:
                    # Flatten, transform, reshape
                    # Note: Handle NaN scaling if necessary, though features should be filled
                    scaled = scaler.transform(feat_to_scale.reshape(T*N, 99))
                    scaled = scaled.reshape(T, N, 99).astype(np.float32)
                else:
                    scaled = feat_to_scale

                # Recombine
                feat_scaled = np.concatenate([scaled, raw_coords], axis=-1)
                test_sequences_scaled.append(feat_scaled)

            # Convert to tensor
            features_list = [torch.from_numpy(f).float() for f in test_sequences_scaled]
            features = torch.stack(features_list).to(self.cfg.DEVICE)

            # Predict
            with torch.no_grad():
                # Model outputs cumulative displacement for Horizon steps
                pred_dx, pred_dy = model(features=features, sides=sides) 
                preds = torch.stack([pred_dx, pred_dy], dim=-1) # (N_seq, H, 2)
                all_preds.append(preds.cpu().numpy())

        # 5. Averaging
        ens_preds = np.mean(all_preds, axis=0)  # (N_seq, H, 2)
        H = ens_preds.shape[1]

        # 6. Map Predictions back to Test DataFrame
        # Create a lookup dictionary for fast access
        # Key: (game_id, play_id, nfl_id) -> Prediction Array (H, 2)
        pred_map = {}
        for i, key in enumerate(test_seq_ids):
            pred_map[key] = ens_preds[i]

        predictions_x = []
        predictions_y = []

        # Iterate over the required target rows
        # Vectorizing this part is tricky because of the lookup, but loop is fast enough for inference batch sizes
        for _, row in test_pd.iterrows():
            key = (row['game_id'], row['play_id'], row['nfl_id'])
            
            # frame_id in test starts at 1. Python index starts at 0.
            # We need to map frame_id 1 -> index 0
            t_idx = int(row['frame_id']) - 1
            
            if key in pred_map and key in last_pos_map:
                # Clamp time index to horizon
                t_idx = min(max(0, t_idx), H - 1)
                
                dx = pred_map[key][t_idx, 0]
                dy = pred_map[key][t_idx, 1]
                
                last_x, last_y = last_pos_map[key]
                
                predictions_x.append(float(last_x + dx))
                predictions_y.append(float(last_y + dy))
            else:
                # Fallback if player sequence wasn't generated
                predictions_x.append(0.0)
                predictions_y.append(0.0)

        return pd.DataFrame({'x': predictions_x, 'y': predictions_y})


class PredictorT(PredictorB):
    def __init__(self, cfg):
        self.cfg = cfg
        self.feature_builder = FeatureBuilderB(cfg)
        self.folds = []
        for f in range(1, cfg.N_FOLDS + 1):
            save_dir = os.path.join(cfg.PRETRAIN_DIR, f'fold_{f}')
            if not os.path.exists(save_dir):
                print(f"Warning: Fold directory not found, skipping: {save_dir}")
                continue
                
            meta = joblib.load(os.path.join(save_dir, "meta.pkl"))
            scalers = joblib.load(os.path.join(save_dir, "scalers.pkl"))

            model = TET(
                Ft=meta['Ft'],
                Fn=meta['Fn'],
                Fe=meta['Fe'],
                horizon=meta['horizon'],
                d_model=meta['d_model'],
                dropout=meta['dropout'],
                negative_slope=meta.get('negative_slope', 0.1),
                window_size=meta.get('window_size', None)
            )

            model.load_state_dict(torch.load(os.path.join(save_dir, "model_best.pth"), map_location=cfg.DEVICE))
            model.to(cfg.DEVICE).eval()
            self.folds.append((model, scalers, meta))
            
        print(f"PredictorB initialized with {len(self.folds)} models.")


class PredictorTNew(PredictorG):
    def __init__(self, cfg):
        self.cfg = cfg
        self.feature_extractor = FeatureBuilderD(cfg)
        self.feature_builder = self.feature_extractor
        self.models = []
        self.scalers = []
        self._load_artifacts()

    def _load_artifacts(self):
        print(f"Loading models on {self.cfg.DEVICE}...")
        
        for fold in range(1, self.cfg.N_FOLDS + 1):
            checkpoint_dir = self.cfg.CHECKPOINT_DIR / f"fold_{fold}"
            checkpoint_path = checkpoint_dir / "model_averaged.pt"
            scaler_path = checkpoint_dir / "scaler.pkl"

            if not checkpoint_path.exists():
                print(f"  Fold {fold}: Checkpoint not found at {checkpoint_path}, skipping")
                continue

            # 1. Load Model
            try:
                model = NEWTET(
                    Ft=99,
                    Fn=99,
                    Fe=9,
                    horizon=94,
                    d_model=192,  
                    dropout=0.15 ,
                    n_heads=4, 
                    depth=2, 
                    negative_slope=0.2,
                    window_size=10,
                    use_unified_input=True  
                ).to(self.cfg.DEVICE)
                
                state_dict = torch.load(checkpoint_path, map_location=self.cfg.DEVICE)
                model.load_state_dict(state_dict)
                model.eval()
                self.models.append(model)
            except Exception as e:
                print(f"Error loading model fold {fold}: {e}")
                continue

            # 2. Load Scaler
            try:
                if scaler_path.exists():
                    with open(scaler_path, 'rb') as f:
                        scaler = pickle.load(f)
                    self.scalers.append(scaler)
                else:
                    print(f"  Fold {fold}: Scaler not found, using None")
                    self.scalers.append(None)
            except Exception as e:
                print(f"Error loading scaler fold {fold}: {e}")
                self.scalers.append(None)

        print(f"  Successfully loaded {len(self.models)} folds")