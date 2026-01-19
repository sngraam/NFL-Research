import numpy as np
import pandas as pd
import gc

class FeatureExtractorANEW:
    def __init__(self):
        self.name = "FeatureExtractorANEW"

    def extract_features(self, df: pd.DataFrame) -> (pd.DataFrame, list):
        # 1. Immediate Downcasting to save RAM
        numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
        for col in df.columns:
            col_type = df[col].dtypes
            if col_type in numerics:
                if 'float' in str(col_type):
                    df[col] = df[col].astype(np.float32)
                # Do not downcast GameID (needs high precision/int64)

        # Convert degrees to radians for numpy
        dir_rad = np.radians(df['dir'].values)
        o_rad = np.radians(df['o'].values)

        # Decompose Speed (Velocity)
        df['vx'] = df['s'] * np.cos(dir_rad)
        df['vy'] = df['s'] * np.sin(dir_rad)

        # Decompose Acceleration
        df['ax'] = df['a'] * np.cos(dir_rad)
        df['ay'] = df['a'] * np.sin(dir_rad)

        # Orientation Vector
        df['ox'] = np.cos(o_rad)
        df['oy'] = np.sin(o_rad)

        dx = df['ball_land_x'] - df['x']
        dy = df['ball_land_y'] - df['y']

        df['dist_to_ball'] = np.sqrt(dx**2 + dy**2)

        # Time to arrival (Simple physics approximation)
        # Avoid division by zero
        df['time_to_land'] = df['dist_to_ball'] / (df['s'] + 0.1)

        # Velocity towards ball (Dot Product)
        # (vx * dx + vy * dy) / dist
        df['v_towards_ball'] = (df['vx'] * dx + df['vy'] * dy) / (df['dist_to_ball'] + 1e-6)

        # Is player facing the ball? (Dot product of Orientation and vector to ball)
        df['facing_ball_dot'] = (df['ox'] * dx + df['oy'] * dy) / (df['dist_to_ball'] + 1e-6)

        # 4. Standardize Roles (One-Hot)
        df['is_target'] = (df['player_role'] == 'Targeted Receiver').astype(np.float32)
        df['is_defense'] = (df['player_side'] == 'Defense').astype(np.float32)

        df = df.sort_values(['game_id', 'play_id', 'nfl_id', 'frame_id'])

        shift_cols = ['vx', 'vy', 's', 'a', 'dist_to_ball']

        # Shift the whole dataframe columns by 1
        shifted = df[shift_cols].shift(1).fillna(0)
        shifted.columns = [f"{c}_lag1" for c in shift_cols]

        is_start_of_play = (df['frame_id'] == 1)

        # Concat lags
        df = pd.concat([df, shifted], axis=1)

        # Zero out lags at start of play
        for c in shifted.columns:
            df.loc[is_start_of_play, c] = 0.0

        # Clean up
        del shifted, dir_rad, o_rad, dx, dy
        gc.collect()

        # Define Feature List
        final_features = [
            'x', 'y', 's', 'a', 'dir', 'o',
            'vx', 'vy', 'ax', 'ay', 'ox', 'oy',
            'ball_land_x', 'ball_land_y',
            'dist_to_ball', 'time_to_land', 'v_towards_ball', 'facing_ball_dot',
            'is_target', 'is_defense',
            'vx_lag1', 'vy_lag1', 's_lag1', 'a_lag1', 'dist_to_ball_lag1'
        ]

        # Ensure float32 one last time
        for c in final_features:
            if c in df.columns:
                df[c] = df[c].astype(np.float32)

        return df
        
class FeatureExtractorA:
    def __init__(self):
        self.name = "FeatureExtractorA"

    @staticmethod
    def _to_inches(h: str) -> float:
        """Converts height string 'feet-inches' to total inches."""
        try:
            feet, inches = str(h).split("-")
            return float(feet) * 12.0 + float(inches)
        except:
            return np.nan

    @staticmethod
    def _compute_neighbor_embeddings(df: pd.DataFrame) -> pd.DataFrame:
        """Internal helper to calculate GNN-lite features on the last known frame."""
        keys = ["game_id", "play_id", "nfl_id"]
        last_frame_df = df.sort_values("frame_id").groupby(keys, as_index=False).last()
        merged = pd.merge(
            last_frame_df[keys + ['x', 'y', 'velocity_x', 'velocity_y', 'player_side']],
            last_frame_df[keys + ['x', 'y', 'velocity_x', 'velocity_y', 'player_side']].rename(columns={'nfl_id': 'nfl_id_nb', 'x': 'x_nb', 'y': 'y_nb', 'velocity_x': 'vx_nb', 'velocity_y': 'vy_nb', 'player_side': 'side_nb'}),
            on=['game_id', 'play_id'],
            how='left'
        )

        # Filter out self-comparisons
        merged = merged[merged['nfl_id'] != merged['nfl_id_nb']]

        # Calculate relative features
        merged['dx'] = merged['x_nb'] - merged['x']
        merged['dy'] = merged['y_nb'] - merged['y']
        merged['dist'] = np.sqrt(merged['dx']**2 + merged['dy']**2)
        merged['dvx'] = merged['vx_nb'] - merged['velocity_x']
        merged['dvy'] = merged['vy_nb'] - merged['velocity_y']

        # Rank neighbors by distance
        merged['rnk'] = merged.groupby(keys)['dist'].rank(method="first")

        # Keep only the 10 nearest neighbors
        merged = merged[merged['rnk'] <= 10]

        # Aggregate features (weighted by distance)
        merged['is_ally'] = (merged['side_nb'] == merged['player_side']).astype(int)

        agg_funcs = {
            'dx': ['mean', 'std'],
            'dy': ['mean', 'std'],
            'dvx': ['mean', 'std'],
            'dvy': ['mean', 'std'],
            'dist': ['min', 'mean', 'max']
        }

        # Aggregate by allies and opponents
        ally_aggs = merged[merged['is_ally'] == 1].groupby(keys).agg(agg_funcs)
        ally_aggs.columns = ['gnn_ally_' + '_'.join(col).strip() for col in ally_aggs.columns.values]

        opp_aggs = merged[merged['is_ally'] == 0].groupby(keys).agg(agg_funcs)
        opp_aggs.columns = ['gnn_opp_' + '_'.join(col).strip() for col in opp_aggs.columns.values]

        gnn_df = pd.concat([ally_aggs, opp_aggs], axis=1).reset_index()

        return gnn_df

    @staticmethod
    def _add_strategic_features(df: pd.DataFrame) -> pd.DataFrame:
        gcols = ['game_id', 'play_id']
        df['qb_x'] = df.where(df['player_role'] == 'Passer')['x']
        df['qb_y'] = df.where(df['player_role'] == 'Passer')['y']
        df['qb_x'] = df.groupby(gcols)['qb_x'].transform('first')
        df['qb_y'] = df.groupby(gcols)['qb_y'].transform('first')

        pass_vec_x = df['ball_land_x'] - df['qb_x']
        pass_vec_y = df['ball_land_y'] - df['qb_y']
        pass_len = np.sqrt(pass_vec_x**2 + pass_vec_y**2) + 1e-6

        # Unit vector of the pass
        upass_x = pass_vec_x / pass_len
        upass_y = pass_vec_y / pass_len

        player_vec_x = df['x'] - df['qb_x']
        player_vec_y = df['y'] - df['qb_y']


        df['dist_along_pass_lane'] = player_vec_x * upass_x + player_vec_y * upass_y
        df['dist_perp_pass_lane'] = np.abs(player_vec_x * upass_y - player_vec_y * upass_x)
        df['min_dist_lane_team'] = df.groupby(gcols + ['player_side'])['dist_perp_pass_lane'].transform('min')

        df['lane_cloggers_5yd'] = (df['dist_perp_pass_lane'] < 5).astype(int)
        df['num_lane_cloggers'] = df.groupby(gcols + ['side_offense'])['lane_cloggers_5yd'].transform('sum')

        df.drop(columns=['qb_x', 'qb_y', 'lane_cloggers_5yd'], inplace=True)
        return df

    def extract_features(self, df: pd.DataFrame) -> (pd.DataFrame, list[str]):

        df['height_inches'] = df['player_height'].apply(self._to_inches).fillna(72.0)
        df['bmi'] = (df['player_weight'] / (df['height_inches']**2 + 1e-6)) * 703.0

        dir_rad = np.radians(df['dir'])
        df['velocity_x'] = df['s'] * np.cos(dir_rad)
        df['velocity_y'] = df['s'] * np.sin(dir_rad)
        df['acceleration_x'] = df['a'] * np.cos(dir_rad)
        df['acceleration_y'] = df['a'] * np.sin(dir_rad)

        dx_ball = df['ball_land_x'] - df['x']
        dy_ball = df['ball_land_y'] - df['y']
        df['dist_to_ball'] = np.sqrt(dx_ball**2 + dy_ball**2)
        df['time_to_ball_land_spot'] = df['dist_to_ball'] / (df['s'] + 1e-6)
        # Field width is 53.3 yards
        df['dist_to_sideline'] = np.minimum(df['y'], 53.3 - df['y'])
        angle_diff = np.abs(df['o'] - df['dir'])
        df['orientation_motion_alignment'] = np.minimum(angle_diff, 360 - angle_diff)

        # Velocity component towards the ball (v_para)
        ux, uy = dx_ball / (df['dist_to_ball'] + 1e-6), dy_ball / (df['dist_to_ball'] + 1e-6)
        df['v_para'] = df['velocity_x'] * ux + df['velocity_y'] * uy
        df['heading_alignment'] = np.cos(dir_rad) * ux + np.sin(dir_rad) * uy

        df['role_targeted_receiver'] = (df['player_role'] == 'Targeted Receiver').astype(np.int8)
        df['role_defensive_coverage'] = (df['player_role'] == 'Defensive Coverage').astype(np.int8)
        df['side_offense'] = (df['player_side'] == 'Offense').astype(np.int8)
        dir_rad = np.radians(df['dir'])
        umotion_x = np.cos(dir_rad)
        umotion_y = np.sin(dir_rad)

        # The 2D cross-product gives the sine of the angle between the vectors
        df['sin_dir_to_ball'] = umotion_x * uy - umotion_y * ux

        df = self._add_strategic_features(df)
        gcols = ['game_id', 'play_id']
        df['tr_x'] = df.where(df['role_targeted_receiver'] == 1)['x']
        df['tr_y'] = df.where(df['role_targeted_receiver'] == 1)['y']

        df['tr_vx'] = df.where(df['role_targeted_receiver'] == 1)['velocity_x']
        df['tr_vy'] = df.where(df['role_targeted_receiver'] == 1)['velocity_y']

        df['tr_x'] = df.groupby(gcols)['tr_x'].transform('first').fillna(0)
        df['tr_y'] = df.groupby(gcols)['tr_y'].transform('first').fillna(0)
        df['dist_to_tr'] = np.sqrt((df['tr_x'] - df['x'])**2 + (df['tr_y'] - df['y'])**2).fillna(0.0)


        # Calculate the vector from the player to the TR
        dx_to_tr = df['tr_x'] - df['x'] # Requires re-computing tr_x, or do it once
        dy_to_tr = df['tr_y'] - df['y']

        # Calculate the relative velocity vector
        rel_vx = df['tr_vx'] - df['velocity_x']
        rel_vy = df['tr_vy'] - df['velocity_y']

        df['gap_closing_rate_tr'] = (rel_vx * dx_to_tr + rel_vy * dy_to_tr) / (df['dist_to_tr'] + 1e-6)

        df.drop(columns=['tr_x', 'tr_y', 'tr_vx', 'tr_vy'], inplace=True)
        df = df.sort_values(["game_id", "play_id", "nfl_id", "frame_id"])
        gcols_player = ["game_id", "play_id", "nfl_id"]

        ts_cols = ["velocity_x", "velocity_y", "s", "a", "dist_to_ball", "v_para", "heading_alignment", "dist_to_tr"]

        for c in ts_cols:
            df[f"{c}_delta"] = df.groupby(gcols_player)[c].diff()
            df[f"{c}_lag1"] = df.groupby(gcols_player)[c].shift(1)
            df[f"{c}_rolling_mean_3"] = df.groupby(gcols_player)[c].rolling(3, min_periods=1).mean().reset_index(level=[0,1,2], drop=True)


        gnn_df = self._compute_neighbor_embeddings(df)
        df = df.merge(gnn_df, on=["game_id", "play_id", "nfl_id"], how='left')
        df.fillna(0.0, inplace=True)

        return df