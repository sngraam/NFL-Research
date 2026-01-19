
import os
from pathlib import Path
import polars as pl
import pandas as pd

import kaggle_evaluation.nfl_inference_server
import time

from tta import tta
from predict_logics import (
    PredictorA, PredictorAOLD, PredictorB, PredictorC, 
    PredictorD, PredictorG, PredictorT, PredictorTNew
    )

from config import (
    CONFIG_A, CONFIG_A_OLD, CONFIG_B, CONFIG_C, CONFIG_D, 
    CONFIG_G, CONFIG_T, CONFIG_NETE
    )


predictor_a = PredictorA(CONFIG_A()) # new ST Model
predictor_a_old = PredictorAOLD(CONFIG_A_OLD())  # old ST

predictor_b = PredictorB(CONFIG_B()) # Old GNN Kh0a Model
predictor_g = PredictorG(CONFIG_G()) # new GNN with Tang Fetures

predictor_c = PredictorC(CONFIG_C()) # Role ST (Outdated)
predictor_d = PredictorD(CONFIG_D()) # tang st model

predictor_t_old = PredictorT(CONFIG_T()) # old temproalEncoderTransfomer
predictor_t = PredictorTNew(CONFIG_NETE())# New temproalEncoderTransfomer


def predict(test: pl.DataFrame, test_input: pl.DataFrame) -> pl.DataFrame:
    """
    Main prediction function called by the evaluation API.
    """
    # Convert to pandas
    test_pd = test.to_pandas()
    test_input_pd = test_input.to_pandas()

    preds_a = tta(predictor_a, test_pd, test_input_pd)
    preds_b = tta(predictor_b, test_pd, test_input_pd,length_flip=True)
    preds_g = tta(predictor_g, test_pd, test_input_pd, length_flip=True)
    preds_c = tta(predictor_c, test_pd, test_input_pd)
    preds_d = tta(predictor_d, test_pd, test_input_pd, length_flip=True)
    preds_t = tta(predictor_t, test_pd, test_input_pd, length_flip=True)
    preds_t_old = tta(predictor_t_old, test_pd, test_input_pd,length_flip=True)

    # New ST mix: new ST + (S ST + Role ST)
    st_mix = (0.70 * preds_a.values) + (0.30 * preds_c.values)

    # New GNN + New TET mix
    gnn_mix = (0.65 * preds_g.values) + (0.35 * preds_t.values)

    # Old GNN + Old TET
    old_gnn_mix = (0.70 * preds_b.values) + (0.30 * preds_t_old.values)

    w_st_mix = 0.22       # ST blend weight
    w_gnn_mix = 0.32      # New GNN+TET
    w_old_gnn_mix = 0.24  # Old GNN+Old TET
    w_d = 0.22            # Tang ST

    final = (
        w_st_mix * st_mix +
        w_gnn_mix * gnn_mix +
        w_old_gnn_mix * old_gnn_mix +
        w_d * preds_d.values
    )

    # Convert back to pandas DataFrame with x,y columns
    final_df = pd.DataFrame(final, columns=["x", "y"])

    # Return Polars DF
    return pl.from_pandas(final_df)

inference_server = kaggle_evaluation.nfl_inference_server.NFLInferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    print("Running local gateway for testing...")
    # The path should point to the competition's root data directory for local testing
    local_data_path = Path("/kaggle/input/nfl-big-data-bowl-2026-prediction/")
    inference_server.run_local_gateway((local_data_path,))
    print("Local gateway run finished.")