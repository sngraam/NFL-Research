import numpy as np
import pandas as pd
from tqdm.auto import tqdm

class FeatureBuilderD:
    def __init__(self, cfg):
        self.cfg = cfg

        self.FEATURE_WHITELIST = (
           
            'x', 'y', 's', 'a',
            'velocity_x', 'velocity_y',
            'acceleration_x', 'acceleration_y',
            'is_offense', 'is_defense',
            'is_receiver', 'is_coverage', 'is_passer',
            'distance_to_ball',
            'ball_direction_x', 'ball_direction_y',
            'normalized_time',
            'is_play_direction_left',
            'geo_endpoint_x', 'geo_endpoint_y',
            'geo_vector_x', 'geo_vector_y', 'geo_distance',
            'geo_required_vx', 'geo_required_vy',
            'geo_velocity_error_x', 'geo_velocity_error_y', 'geo_velocity_error',
            'geo_required_ax', 'geo_required_ay',
            'geo_alignment',
            'pos_quarterback', 'pos_runningback', 'pos_wide_receiver', 'pos_tight_end',
            'pos_offensive_line', 'pos_defensive_line', 'pos_linebacker',
            'pos_cornerback', 'pos_safety',
            'x_lag1', 'x_lag2', 'x_lag3', 'x_lag4', 'x_lag5',
            'y_lag1', 'y_lag2', 'y_lag3', 'y_lag4', 'y_lag5',
            'velocity_x_lag1', 'velocity_x_lag2', 'velocity_x_lag3', 'velocity_x_lag4', 'velocity_x_lag5',
            'velocity_y_lag1', 'velocity_y_lag2', 'velocity_y_lag3', 'velocity_y_lag4', 'velocity_y_lag5',
            's_lag1', 's_lag2', 's_lag3', 's_lag4', 's_lag5',
            'a_lag1', 'a_lag2', 'a_lag3', 'a_lag4', 'a_lag5',

            'x_rolling_mean_3', 'x_rolling_std_3',
            'y_rolling_mean_3', 'y_rolling_std_3',
            'velocity_x_rolling_mean_3', 'velocity_x_rolling_std_3',
            'velocity_y_rolling_mean_3', 'velocity_y_rolling_std_3',
            's_rolling_mean_3', 's_rolling_std_3',
            'x_rolling_mean_5', 'x_rolling_std_5',
            'y_rolling_mean_5', 'y_rolling_std_5',
            'velocity_x_rolling_mean_5', 'velocity_x_rolling_std_5',
            'velocity_y_rolling_mean_5', 'velocity_y_rolling_std_5',
            's_rolling_mean_5', 's_rolling_std_5',
            'velocity_x_delta', 'velocity_y_delta',

            'velocity_x_ema', 'velocity_y_ema', 'speed_ema',
            'player_height_feet', 'player_weight', 'bmi', 'player_age',
        )


        self.POSITION_MAPPING = {
            # Offensive skill positions
            'QB': 'quarterback',
            'RB': 'runningback', 'FB': 'runningback', 'HB': 'runningback',
            'WR': 'wide_receiver',
            'TE': 'tight_end',

            # Offensive line
            'C': 'offensive_line', 'G': 'offensive_line', 'OG': 'offensive_line',
            'LG': 'offensive_line', 'RG': 'offensive_line',
            'T': 'offensive_line', 'OT': 'offensive_line',
            'LT': 'offensive_line', 'RT': 'offensive_line',

            # Defensive line
            'DE': 'defensive_line', 'DT': 'defensive_line',
            'NT': 'defensive_line', 'DL': 'defensive_line',

            # Linebackers
            'ILB': 'linebacker', 'OLB': 'linebacker',
            'MLB': 'linebacker', 'LB': 'linebacker',

            # Defensive backs
            'CB': 'cornerback',
            'SS': 'safety', 'FS': 'safety', 'S': 'safety',
            'DB': 'defensive_back',
        }

        self.POSITION_CATEGORIES = [
            'quarterback', 'runningback', 'wide_receiver', 'tight_end',
            'offensive_line', 'defensive_line', 'linebacker',
            'cornerback', 'safety'
        ]

    def height_to_feet(self, height_str):
        try:
            ft, inches = map(int, str(height_str).split('-'))
            return ft + inches/12
        except:
            return 6.0

    def compute_geometric_endpoint(self, df):
        df = df.copy()

        # Time to play end
        if 'num_frames_output' in df.columns:
            t_total = df['num_frames_output'] / 10.0
        else:
            t_total = 3.0

        df['time_to_endpoint'] = t_total

        # Initialize with momentum (default rule)
        df['geo_endpoint_x'] = df['x'] + df['velocity_x'] * t_total
        df['geo_endpoint_y'] = df['y'] + df['velocity_y'] * t_total

        # Rule: Targeted Receivers converge to ball
        if 'ball_land_x' in df.columns:
            receiver_mask = df['player_role'] == 'Targeted Receiver'
            df.loc[receiver_mask, 'geo_endpoint_x'] = df.loc[receiver_mask, 'ball_land_x']
            df.loc[receiver_mask, 'geo_endpoint_y'] = df.loc[receiver_mask, 'ball_land_y']

        # Clip to field boundaries
        df['geo_endpoint_x'] = df['geo_endpoint_x'].clip(self.cfg.FIELD_X_MIN, self.cfg.FIELD_X_MAX)
        df['geo_endpoint_y'] = df['geo_endpoint_y'].clip(self.cfg.FIELD_Y_MIN, self.cfg.FIELD_Y_MAX)

        return df


    def add_geometric_features(self, df):

        df = self.compute_geometric_endpoint(df)

        # Vector to geometric endpoint
        df['geo_vector_x'] = df['geo_endpoint_x'] - df['x']
        df['geo_vector_y'] = df['geo_endpoint_y'] - df['y']
        df['geo_distance'] = np.sqrt(df['geo_vector_x']**2 + df['geo_vector_y']**2)

        # Required velocity to reach geometric endpoint
        t = df['time_to_endpoint'] + 0.1
        df['geo_required_vx'] = df['geo_vector_x'] / t
        df['geo_required_vy'] = df['geo_vector_y'] / t

        # Current velocity vs required
        df['geo_velocity_error_x'] = df['geo_required_vx'] - df['velocity_x']
        df['geo_velocity_error_y'] = df['geo_required_vy'] - df['velocity_y']
        df['geo_velocity_error'] = np.sqrt(
            df['geo_velocity_error_x']**2 + df['geo_velocity_error_y']**2
        )

        # Required constant acceleration (a = 2*Δx/t²)
        t_sq = t * t
        df['geo_required_ax'] = (2 * df['geo_vector_x'] / t_sq).clip(-self.cfg.GEOMETRIC_CLIP_ACCEL, self.cfg.GEOMETRIC_CLIP_ACCEL)
        df['geo_required_ay'] = (2 * df['geo_vector_y'] / t_sq).clip(-self.cfg.GEOMETRIC_CLIP_ACCEL, self.cfg.GEOMETRIC_CLIP_ACCEL)

        # Alignment with geometric path
        velocity_mag = np.sqrt(df['velocity_x']**2 + df['velocity_y']**2)
        geo_unit_x = df['geo_vector_x'] / (df['geo_distance'] + 0.1)
        geo_unit_y = df['geo_vector_y'] / (df['geo_distance'] + 0.1)
        df['geo_alignment'] = (
            df['velocity_x'] * geo_unit_x + df['velocity_y'] * geo_unit_y
        ) / (velocity_mag + 0.1)

        return df


    def add_temporal_features(self, df):

        df = df.copy()

        # Group columns
        gcols = ['game_id', 'play_id', 'nfl_id']

        # --- Lags 1-5 (30 features) ---
        for lag in [1, 2, 3, 4, 5]:
            for col in ['x', 'y', 'velocity_x', 'velocity_y', 's', 'a']:
                if col in df.columns:
                    df[f'{col}_lag{lag}'] = df.groupby(gcols)[col].shift(lag)

        # --- Rolling statistics (20 features) ---
        for window in [3, 5]:
            for col in ['x', 'y', 'velocity_x', 'velocity_y', 's']:
                if col in df.columns:
                    df[f'{col}_rolling_mean_{window}'] = (
                        df.groupby(gcols)[col]
                          .rolling(window, min_periods=1).mean()
                          .reset_index(level=[0,1,2], drop=True)
                    )
                    df[f'{col}_rolling_std_{window}'] = (
                        df.groupby(gcols)[col]
                          .rolling(window, min_periods=1).std()
                          .reset_index(level=[0,1,2], drop=True)
                    )

        # --- Velocity deltas (2 features) ---
        for col in ['velocity_x', 'velocity_y']:
            if col in df.columns:
                df[f'{col}_delta'] = df.groupby(gcols)[col].diff()

        # --- EMA (3 features) ---
        df['velocity_x_ema'] = df.groupby(gcols)['velocity_x'].transform(
            lambda x: x.ewm(alpha=0.3, adjust=False).mean()
        )
        df['velocity_y_ema'] = df.groupby(gcols)['velocity_y'].transform(
            lambda x: x.ewm(alpha=0.3, adjust=False).mean()
        )
        df['speed_ema'] = df.groupby(gcols)['s'].transform(
            lambda x: x.ewm(alpha=0.3, adjust=False).mean()
        )

        return df

    def add_position_and_body_features(self, df):

        df = df.copy()

        df['position_category'] = df['player_position'].map(self.POSITION_MAPPING)
        df['position_category'] = df['position_category'].fillna('other')

        for pos_cat in self.POSITION_CATEGORIES:
            df[f'pos_{pos_cat}'] = (df['position_category'] == pos_cat).astype(np.int8)


        # Height
        df['player_height_feet'] = df['player_height'].apply(self.height_to_feet)

        # BMI
        height_parts = df['player_height'].str.split('-', expand=True)
        df['height_inches'] = height_parts[0].astype(float) * 12 + height_parts[1].astype(float)
        df['bmi'] = (df['player_weight'] / (df['height_inches']**2)) * 703

        # Age
        df['game_year'] = df['game_id'].astype(str).str[:4].astype(int)
        df['birth_year'] = pd.to_datetime(df['player_birth_date']).dt.year
        df['player_age'] = df['game_year'] - df['birth_year']

        return df


    def create_basic_features(self, df):

        df = df.copy()


        # NFL coordinate system: x=longitudinal, y=lateral, dir=angle from north (clockwise)
        dir_rad = np.deg2rad(df['dir'].fillna(0.0).astype('float32'))
        df['velocity_x'] = df['s'] * np.sin(dir_rad)  # FIXED: was cos, should be sin
        df['velocity_y'] = df['s'] * np.cos(dir_rad)  # FIXED: was sin, should be cos

        # Acceleration decomposition from (a, dir)
        df['acceleration_x'] = df['a'] * np.cos(dir_rad)
        df['acceleration_y'] = df['a'] * np.sin(dir_rad)

        # Role flags
        df['is_offense'] = (df['player_side'] == 'Offense').astype(np.int8)
        df['is_defense'] = (df['player_side'] == 'Defense').astype(np.int8)
        df['is_receiver'] = (df['player_role'] == 'Targeted Receiver').astype(np.int8)
        df['is_coverage'] = (df['player_role'] == 'Defensive Coverage').astype(np.int8)
        df['is_passer'] = (df['player_role'] == 'Passer').astype(np.int8)

        # Ball landing geometry
        if 'ball_land_x' in df.columns:
            ball_dx = df['ball_land_x'] - df['x']
            ball_dy = df['ball_land_y'] - df['y']
            dist = np.hypot(ball_dx, ball_dy)
            df['distance_to_ball'] = dist
            inv = 1.0 / (dist + 1e-6)
            df['ball_direction_x'] = ball_dx * inv
            df['ball_direction_y'] = ball_dy * inv

        # Normalized time
        df['frames_elapsed'] = df.groupby(['game_id', 'play_id', 'nfl_id']).cumcount()
        df['normalized_time'] = df.groupby(['game_id', 'play_id', 'nfl_id'])['frames_elapsed'].transform(
            lambda x: x / (x.max() + 1e-9)
        )

        # Play direction
        if 'play_direction' in df.columns:
            df['is_play_direction_left'] = (df['play_direction'] == 'left').astype(np.int8)
        else:
            df['is_play_direction_left'] = np.int8(1)

        df = self.add_position_and_body_features(df)
        df = self.add_geometric_features(df)
        df = self.add_temporal_features(df)

        # Fill NaN values (from lags, rolling, etc.)
        df = df.fillna(0.0)

        return df

    def create_test_sequence_from_dataframe(self, test_input_df, game_id, play_id, nfl_id):

        feature_cols = list(self.FEATURE_WHITELIST)

        # Get play data
        play_mask = (test_input_df['game_id'] == game_id) & (test_input_df['play_id'] == play_id)
        play_df = test_input_df[play_mask]

        if len(play_df) == 0:
            return None

        # Get target player trajectory
        target_traj = play_df[play_df['nfl_id'] == nfl_id].sort_values('frame_id')

        if len(target_traj) == 0:
            return None

        # Get last window_size frames
        target_traj = target_traj.tail(self.cfg.WINDOW_SIZE)
        n_frames = len(target_traj)

        # Build (T, N, D) features
        T = self.cfg.WINDOW_SIZE
        N = 1 + self.cfg.K_NEIGHBORS
        D = len(feature_cols) + 2  # +2 for raw x, y

        features = np.zeros((T, N, D), dtype=np.float32)
        mask = np.ones((T, N), dtype=bool)
        sides = np.zeros((T, N), dtype=np.int8)

        # Side mapping
        side_map = {'Offense': 0, 'Defense': 1}

        for t, (_, target_row) in enumerate(target_traj.iterrows()):
            frame_id = target_row['frame_id']

            # Get all players in this frame
            frame_players = play_df[play_df['frame_id'] == frame_id]

            if len(frame_players) == 0:
                continue

            # Target player features
            target_features = target_row[feature_cols].values.astype(np.float32)
            features[t, 0, :-2] = target_features
            features[t, 0, -2] = target_row['x']  # raw x
            features[t, 0, -1] = target_row['y']  # raw y
            mask[t, 0] = False
            sides[t, 0] = side_map.get(target_row['player_side'], 0)

            # Get neighbors
            other_players = frame_players[frame_players['nfl_id'] != nfl_id]

            if len(other_players) > 0:
                target_pos = np.array([target_row['x'], target_row['y']])
                other_positions = other_players[['x', 'y']].values

                # Compute distances
                distances = np.sqrt(((other_positions - target_pos) ** 2).sum(axis=1))
                sorted_indices = np.argsort(distances)

                # Select K neighbors (adaptive with radius)
                if self.cfg.ADAPTIVE_NEIGHBORS:
                    within_radius = distances <= self.cfg.NEIGHBOR_RADIUS
                    if within_radius.sum() >= self.cfg.K_NEIGHBORS:
                        neighbor_indices = sorted_indices[distances[sorted_indices] <= self.cfg.NEIGHBOR_RADIUS][:self.cfg.K_NEIGHBORS]
                    else:
                        neighbor_indices = sorted_indices[:self.cfg.K_NEIGHBORS]
                else:
                    neighbor_indices = sorted_indices[:self.cfg.K_NEIGHBORS]

                # Fill neighbor features
                for n, idx in enumerate(neighbor_indices, start=1):
                    if n < N and idx < len(other_players):
                        neighbor_row = other_players.iloc[idx]
                        neighbor_features = neighbor_row[feature_cols].values.astype(np.float32)
                        features[t, n, :-2] = neighbor_features
                        features[t, n, -2] = neighbor_row['x']
                        features[t, n, -1] = neighbor_row['y']
                        mask[t, n] = False
                        sides[t, n] = side_map.get(neighbor_row['player_side'], 0)

        # Handle padding if fewer frames
        if n_frames < T:
            pad_len = T - n_frames
            features_new = np.zeros((T, N, D), dtype=np.float32)
            features_new[-n_frames:] = features[:n_frames]
            mask_new = np.ones((T, N), dtype=bool)
            mask_new[-n_frames:] = mask[:n_frames]
            sides_new = np.zeros((T, N), dtype=np.int8)
            sides_new[-n_frames:] = sides[:n_frames]
            features = features_new
            mask = mask_new
            sides = sides_new

        # Get last position (from last frame, target player, raw coordinates)
        last_x = features[-1, 0, -2]  # Last frame, target player, raw x
        last_y = features[-1, 0, -1]  # Last frame, target player, raw y

        return {
            'features': features,
            'mask': mask,
            'sides': sides,
            'last_x': last_x,
            'last_y': last_y
        }