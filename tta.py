
import pandas as pd
import numpy as np

def length_flip_augmentation(input_df, output_df):
    FIELD_LENGTH = 120.0
    YARDLINE_MAX = 100.0

    input_aug = input_df.copy()

    # Modify game_id to prevent collision
    input_aug['game_id'] = input_aug['game_id'].astype(str) + '_aug2'

    # Position: x-coordinates flip
    input_aug['x'] = FIELD_LENGTH - input_aug['x']
    input_aug['ball_land_x'] = FIELD_LENGTH - input_aug['ball_land_x']

    # Yardline flip (if exists)
    if 'absolute_yardline_number' in input_aug.columns:
        input_aug['absolute_yardline_number'] = YARDLINE_MAX - input_aug['absolute_yardline_number']

    # Angles: reflect about y-axis
    input_aug['dir'] = (360 - input_aug['dir']) % 360
    input_aug['o'] = (360 - input_aug['o']) % 360

    # Play direction flip
    input_aug['play_direction'] = input_aug['play_direction'].map({
        'left': 'right',
        'right': 'left'
    })

    # Flip output data if provided
    if output_df is not None:
        output_aug = output_df.copy()
        output_aug['game_id'] = output_aug['game_id'].astype(str) + '_aug2'
        output_aug['x'] = FIELD_LENGTH - output_aug['x']
        return input_aug, output_aug
    else:
        return input_aug, None
        
def width_flip_augmentation(input_df, output_df):
    FIELD_WIDTH = 53.3

    input_aug = input_df.copy()

    # Modify game_id to prevent collision
    input_aug['game_id'] = input_aug['game_id'].astype(str) + '_aug1'

    # Position: y-coordinates flip
    input_aug['y'] = FIELD_WIDTH - input_aug['y']
    input_aug['ball_land_y'] = FIELD_WIDTH - input_aug['ball_land_y']

    # Angles: reflect about x-axis
    input_aug['dir'] = (180 - input_aug['dir']) % 360
    input_aug['o'] = (180 - input_aug['o']) % 360

    # Mirror output data if provided
    if output_df is not None:
        output_aug = output_df.copy()
        output_aug['game_id'] = output_aug['game_id'].astype(str) + '_aug1'
        output_aug['y'] = FIELD_WIDTH - output_aug['y']
        return input_aug, output_aug
    else:
        return input_aug, None

def tta(predictor, test_pd, test_input_pd, batch=False, length_flip=False,l_and_w_flip=False):
    """
    TTA with optional width and length flips.
    """
    FIELD_WIDTH = 53.3
    FIELD_LENGTH = 120.0

    # Original prediction (always)
    preds_list = []
    pred_original = predictor.predict(test_pd, test_input_pd)
    preds_list.append(pred_original)

    # Width flip augmentation
    test_input_width_flipped, _ = width_flip_augmentation(test_input_pd, None)
    # keep grouping by original game_id
    test_input_width_flipped['game_id'] = test_input_pd['game_id'].values
    preds_width_flipped = predictor.predict(test_pd, test_input_width_flipped)
    # invert the width flip back to original coordinates
    preds_width_unflipped = pd.DataFrame({
        'x': preds_width_flipped['x'].values,
        'y': FIELD_WIDTH - preds_width_flipped['y'].values
    })
    preds_list.append(preds_width_unflipped)

    # Optional length flip augmentation
    if length_flip:
        test_input_length_flipped, _ = length_flip_augmentation(test_input_pd, None)
        test_input_length_flipped['game_id'] = test_input_pd['game_id'].values
        preds_length_flipped = predictor.predict(test_pd, test_input_length_flipped)
        preds_length_unflipped = pd.DataFrame({
            'x': FIELD_LENGTH - preds_length_flipped['x'].values,
            'y': preds_length_flipped['y'].values
        })
        preds_list.append(preds_length_unflipped)
        if l_and_w_flip:
            test_input_width_length_flipped, _ = length_flip_augmentation(test_input_width_flipped, None)
            test_input_width_length_flipped['game_id'] = test_input_pd['game_id'].values
            preds_width_length_flipped = predictor.predict(test_pd, test_input_width_length_flipped)
            preds_width_length_unflipped = pd.DataFrame({
                'x': FIELD_LENGTH - preds_width_length_flipped['x'].values,
                'y': FIELD_WIDTH - preds_width_length_flipped['y'].values
            })
            preds_list.append(preds_width_length_unflipped)
        
    # Average all available predictions
    # convert list of DataFrames to numpy arrays for averaging
    xs = np.stack([p['x'].values for p in preds_list], axis=1)  # shape (N, n_augment)
    ys = np.stack([p['y'].values for p in preds_list], axis=1)
    avg_x = xs.mean(axis=1)
    avg_y = ys.mean(axis=1)

    result = pd.DataFrame({'x': avg_x, 'y': avg_y})
    return result