# src/tsc/preprocess/pipeline.py

"""Contains pipeline used to preprocess data."""

import numpy as np
from .brfss import sentinels_to_nan, map_12_to_10
from tsc.utils import (
    standardize,
    is_categorical,
    col_get_mode,
    one_hot_encoding,
    add_bias_term,
)


def preprocess_data(
    x_ft,
    x_tr=None,
    add_bias=True,
    min_vals_continuous=15,
    clip_lower_percentile=0.1,
    clip_upper_percentile=99.9,
):
    """
    Preprocessing pipeline for BRFSS-dataset, fit on x_fit and applied to x_transform.

    Steps:
      1) Cast to arrays of float
      2) Change BRFSS sentinels & infinity values to NaN
      3) Assign columns to categorical or continuous
      4) For categorical columns:
         - Map {1,2}-values (BRFSS yes/no) to {1,0}
         - Replace NaN with mode (= most frequent finite value)
         - One-hot encode using categories from x_fit
      5) For continuous columns:
         - Replace NaN with medians from x_fit
         - Clip extreme values to lower/upper percentiles
         - Standardize with mean/std from x_fit
      6) Concatenate continuous columns and one-hot categorical columns
      7) Add (optional) bias term as first column

    Returns:
      Transformed x_transform as a NumPy array.
    """

    # 1) Cast to arrays of float
    x_ft = np.asarray(x_ft, dtype=float)
    if x_tr is None:
        x_tr = x_ft
    x_fit = np.asarray(x_ft, dtype=float)
    x_transform = np.asarray(x_tr, dtype=float)

    # 2) Change BRFSS sentinels & infinity values to NaN
    x_fit = sentinels_to_nan(x_fit)
    x_transform = sentinels_to_nan(x_transform)

    # 3) Assign columns to categorical or continuous
    categoric_cols, continuous_cols = is_categorical(x_fit, min_vals_continuous)

    # 4) For categorical columns:
    cat_cols = []
    for col in categoric_cols:
        x_fit_col = x_fit[:, col].copy()
        x_tr_col = x_transform[:, col].copy()

        ### Map {1,2}-values (BRFSS yes/no) to {1,0}
        x_fit_col = map_12_to_10(x_fit_col)
        x_tr_col = map_12_to_10(x_tr_col)

        ### Replace NaN with mode (= most frequent finite value)
        mode_value = col_get_mode(x_fit_col)
        x_fit_col[~np.isfinite(x_fit_col.copy())] = mode_value
        x_tr_col[~np.isfinite(x_tr_col.copy())] = mode_value

        ### One-hot encode using categories from x_fit
        categories = np.unique(x_fit_col[np.isfinite(x_fit_col)])
        one_hot_col = one_hot_encoding(x_tr_col, categories)
        cat_cols.append(one_hot_col)

    # 5) For continuous columns:
    cont_cols = []
    if continuous_cols:
        x_fit_cont = x_fit[:, continuous_cols].copy()
        x_tr_cont = x_transform[:, continuous_cols].copy()

        ### Replace NaN with medians from x_fit
        medians = np.nanmedian(x_fit_cont, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)

        nan_mask_fit = ~np.isfinite(x_fit_cont)
        nan_mask_tr = ~np.isfinite(x_tr_cont)
        if nan_mask_fit.any():
            x_fit_cont[nan_mask_fit] = np.take(medians, np.where(nan_mask_fit)[1])
        if nan_mask_tr.any():
            x_tr_cont[nan_mask_tr] = np.take(medians, np.where(nan_mask_tr)[1])

        ### Clip extreme values to lower/upper percentiles
        lower_clip = np.nanpercentile(x_fit_cont, clip_lower_percentile, axis=0)
        upper_clip = np.nanpercentile(x_fit_cont, clip_upper_percentile, axis=0)

        lower_clip = np.where(
            ~np.isfinite(lower_clip), np.nanmin(x_fit_cont, axis=0), lower_clip
        )
        upper_clip = np.where(
            ~np.isfinite(upper_clip), np.nanmax(x_fit_cont, axis=0), upper_clip
        )

        equality = ~(upper_clip > lower_clip)
        upper_clip = np.where(equality, lower_clip + 1.0, upper_clip)

        x_tr_cont = np.minimum(np.maximum(x_tr_cont, lower_clip), upper_clip)

        ### Standardize with mean/std from x_fit
        x_tr_cont = standardize(x_fit_cont, x_tr_cont)
        cont_cols.append(x_tr_cont)

    # 6) Concatenate continuous columns and one-hot categorical columns
    all_cols = []
    if cont_cols:
        all_cols.append(cont_cols[0])
    if cat_cols:
        all_cols.append(np.hstack(cat_cols) if len(cat_cols) > 1 else cat_cols[0])

    x_transform_final = (
        np.hstack(all_cols)
        if all_cols
        else np.zeros((x_transform.shape[0], 0), dtype=float)
    )

    # 7) Add (optional) bias term as first column
    if add_bias:
        x_transform_final = add_bias_term(x_transform_final)

    return x_transform_final
