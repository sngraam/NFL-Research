
from pathlib import Path
import torch

class CONFIG_A:
    ASSET_DIR = Path("/kaggle/input/59-cv-old-st")
    MODEL_DIR = ASSET_DIR / "st_transformer_outputs"
    FEATURE_COLS_PATH = ASSET_DIR / "feature_cols.joblib"

    WINDOW_SIZE = 10
    MAX_PLAYERS = 22
    MAX_FUTURE_HORIZON = 94
    HIDDEN_DIM = 128
    N_FOLDS = 5
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    MAX_SPEED = 15.0
    SMOOTHING_WINDOW = 7
    SMOOTHING_POLY = 2

class CONFIG_A_OLD(CONFIG_A):
    ASSET_DIR = Path("/kaggle/input/st-transfomer-nn-v3")

class CONFIG_B:
    PRETRAIN_DIR = '/kaggle/input/nfl-big-data-bowl-2026-private/gnn-14-11'
    WINDOW_SIZE = 15
    N_FOLDS = 5
    K_NEIGH = 9
    RADIUS = 40.0
    FIELD_X_MIN, FIELD_X_MAX = 0.0, 120.0
    FIELD_Y_MIN, FIELD_Y_MAX = 0.0, 53.3
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CONFIG_C(CONFIG_A):
    """Configuration for the Role-Aware Transformer Model (C)"""
    ASSET_DIR = Path("/kaggle/input/st-role-transfomer")
    MODEL_DIR = ASSET_DIR / "st_transformer_outputs"
    FEATURE_COLS_PATH = ASSET_DIR / "feature_cols.joblib"
    ROLE_MAP_PATH = MODEL_DIR / "role_map.pkl"
    N_LAYERS = 2
    N_HEADS = 4
    DROPOUT = 0.1
    ROLE_EMBED_DIM = 8

class CONFIG_D:
    DATA_DIR = Path("/kaggle/input/nfl-big-data-bowl-2026-prediction")
    CHECKPOINT_DIR = Path("/kaggle/input/bdbp-data/st_transformer_2_checkpoint_avg_a") 
    
    # Model Hyperparameters (Must match training)
    WINDOW_SIZE = 10 
    MAX_FUTURE_HORIZON = 94
    TRANSFORMER_LAYERS = 4
    ATTENTION_HEADS = 8
    HIDDEN_DIM = 192
    FFN_DIM = 768
    DROPOUT = 0.15
    ATTENTION_DROPOUT = 0.15
    
    # K-NN
    K_NEIGHBORS = 7
    NEIGHBOR_RADIUS = 30.0
    ADAPTIVE_NEIGHBORS = True

    # Feature Dimensions
    FEATURE_WHITELIST_LEN = 99 # Based on your featured.py count
    FEATURE_DIM = 101          # 99 + 2 (raw x,y)

    # Boundaries
    FIELD_X_MIN, FIELD_X_MAX = 0.0, 120.0
    FIELD_Y_MIN, FIELD_Y_MAX = 0.0, 53.3
    
    # Geometric config needed for FeatureBuilder
    GEOMETRIC_CLIP_ACCEL = 10.0
    
    N_FOLDS = 5
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CONFIG_G(CONFIG_D):
    CHECKPOINT_DIR = Path("/kaggle/input/bdbp-data/st_transformer_2_k_checkpoint_a_averaged/")

class CONFIG_T(CONFIG_B):
    PRETRAIN_DIR = '/kaggle/input/nfl-big-data-bowl-2026-private/gnn-transformerencoder'

class CONFIG_NETE(CONFIG_G):
    CHECKPOINT_DIR = Path("/kaggle/input/bdbp-data/st_transformer_2_l_checkpoint_a_averaged")