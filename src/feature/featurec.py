import numpy as np
import pandas as pd

class FeatureExtractorC:
    def __init__(self):
        self.name = "FeatureExtractorC"
    
    @staticmethod
    def _to_inches(h):
        try:
            a, b = str(h).split("-")
            return float(a) * 12.0 + float(b)
        except Exception:
            return np.nan

    @staticmethod
    def _compute_neighbor_embeddings(df: pd.DataFrame) -> pd.DataFrame:
        keys = ["game_id", "play_id", "nfl_id"]
        last_frame_df = df.sort_values("frame_id").groupby(keys, as_index=False).last()
        merged = pd.merge(
            last_frame_df[keys + ['x', 'y', 'velocity_x', 'velocity_y', 'player_side']],
            last_frame_df[keys + ['x', 'y', 'velocity_x', 'velocity_y', 'player_side']].rename(columns={'nfl_id': 'nfl_id_nb', 'x': 'x_nb', 'y': 'y_nb', 'velocity_x': 'vx_nb', 'velocity_y': 'vy_nb', 'player_side': 'side_nb'}),
            on=['game_id', 'play_id'], how='left'
        )
        merged = merged[merged['nfl_id'] != merged['nfl_id_nb']]
        merged['dx'] = merged['x_nb'] - merged['x']
        merged['dy'] = merged['y_nb'] - merged['y']
        merged['dist'] = np.sqrt(merged['dx']**2 + merged['dy']**2)
        merged['dvx'] = merged['vx_nb'] - merged['velocity_x']
        merged['dvy'] = merged['vy_nb'] - merged['velocity_y']
        merged['rnk'] = merged.groupby(keys)['dist'].rank(method="first")
        merged = merged[merged['rnk'] <= 10]
        merged['is_ally'] = (merged['side_nb'] == merged['player_side']).astype(int)
        agg_funcs = {'dx': ['mean', 'std'], 'dy': ['mean', 'std'], 'dvx': ['mean', 'std'], 'dvy': ['mean', 'std'], 'dist': ['min', 'mean', 'max']}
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

    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df['height_inches'] = df['player_height'].apply(self._to_inches).fillna(72.0)
        df['bmi'] = (df['player_weight'] / (df['height_inches']**2 + 1e-6)) * 703.0
        dir_rad = np.radians(df['dir'])
        df['velocity_x'] = df['s'] * np.cos(dir_rad)
        df['velocity_y'] = df['s'] * np.sin(dir_rad)
        df['acceleration_x'] = df['a'] * np.cos(dir_rad)
        df['acceleration_y'] = df['a'] * np.sin(dir_rad)
        df['velocity_magnitude'] = np.sqrt(df['velocity_x']**2 + df['velocity_y']**2)
        df['acceleration_magnitude'] = np.sqrt(df['acceleration_x']**2 + df['acceleration_y']**2)
        numerator = np.abs(df['velocity_x'] * df['acceleration_y'] - df['velocity_y'] * df['acceleration_x'])
        denominator = (df['s']**3) + 1e-6
        df['path_curvature'] = numerator / denominator
        df['downfield_velocity_component'] = df['velocity_x'] / (df['s'] + 1e-6)
        df['dist_from_los'] = df['x'] - df['absolute_yardline_number']
        dx_ball = df['ball_land_x'] - df['x']
        dy_ball = df['ball_land_y'] - df['y']
        df['dist_to_ball'] = np.sqrt(dx_ball**2 + dy_ball**2)
        df['time_to_ball_land_spot'] = df['dist_to_ball'] / (df['s'] + 1e-6)
        df['dist_to_sideline'] = np.minimum(df['y'], 53.3 - df['y'])
        angle_diff = np.abs(df['o'] - df['dir'])
        df['orientation_motion_alignment'] = np.minimum(angle_diff, 360 - angle_diff)
        ux, uy = dx_ball / (df['dist_to_ball'] + 1e-6), dy_ball / (df['dist_to_ball'] + 1e-6)
        df['v_para'] = df['velocity_x'] * ux + df['velocity_y'] * uy
        df['heading_alignment'] = np.cos(dir_rad) * ux + np.sin(dir_rad) * uy
        df['role_targeted_receiver'] = (df['player_role'] == 'Targeted Receiver').astype(np.int8)
        df['role_defensive_coverage'] = (df['player_role'] == 'Defensive Coverage').astype(np.int8)
        df['side_offense'] = (df['player_side'] == 'Offense').astype(np.int8)
        umotion_x = np.cos(dir_rad)
        umotion_y = np.sin(dir_rad)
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
        df['dist_to_offensive_endzone'] = np.where(df['play_direction'] == 'right', 120 - df['x'], df['x'])
        dx_to_tr = df['tr_x'] - df['x']
        dy_to_tr = df['tr_y'] - df['y']
        rel_vx = df['tr_vx'] - df['velocity_x']
        rel_vy = df['tr_vy'] - df['velocity_y']
        df['gap_closing_rate_tr'] = (rel_vx * dx_to_tr + rel_vy * dy_to_tr) / (df['dist_to_tr'] + 1e-6)
        df.drop(columns=['tr_x', 'tr_y', 'tr_vx', 'tr_vy'], inplace=True)
        df = df.sort_values(["game_id", "play_id", "nfl_id", "frame_id"])
        gcols_player = ["game_id", "play_id", "nfl_id"]
        ts_cols = ["velocity_x", "velocity_y", "s", "a", "dist_to_ball", "v_para", "heading_alignment", "dist_to_tr", 'dist_from_los', 'gap_closing_rate_tr', 'time_to_ball_land_spot', 'dist_to_sideline']
        for c in ts_cols:
            df[f"{c}_delta"] = df.groupby(gcols_player)[c].diff()
            df[f"{c}_lag1"] = df.groupby(gcols_player)[c].shift(1)
            df[f"{c}_rolling_mean_3"] = df.groupby(gcols_player)[c].rolling(3, min_periods=1).mean().reset_index(level=[0,1,2], drop=True)
        gnn_df = self._compute_neighbor_embeddings(df)
        df = df.merge(gnn_df, on=["game_id", "play_id", "nfl_id"], how='left')
        df.fillna(0.0, inplace=True)
        return df