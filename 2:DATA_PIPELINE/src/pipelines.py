from src.data_loader import load_data, dump_data
import pandas as pd
from src.preprocessing import (
    separate_X_y,
    separate_num_cat,
    drop_unecessary_cols,
    drop_duplicates,
    handle_imputation,
    handle_ordihot_encoding,
    handle_scaling,
    find_cats_in_data,
    handle_feature_selection,
)


def data_pipeline(
    data,
    BASE_DATAPATH=None,
    filename=None,
    target_col=None,
    drop=[],
    cats=[],
    ordinal_cats=[],
    feature_selection_threshold=0,
    feature_selection_kbest=None,
):
    if isinstance(data, str) and filename is not None:
        BASE_DATAPATH = data
        data = load_data(BASE_DATAPATH + "raw/" + filename)
    data = drop_duplicates(data)
    if target_col is None:
        target_col = data.columns[-1]
    X, y = separate_X_y(data, target_col)
    X = drop_unecessary_cols(X, drop)
    if not cats:
        cats = find_cats_in_data(X)
    num, cat = separate_num_cat(X, cats)
    imputed_num, _ = handle_imputation(num, "mean")
    imputed_cat, _ = handle_imputation(cat, "most_frequent")

    scaled_num, _ = handle_scaling(imputed_num, "standard")
    ordinal_encoded_cats = pd.DataFrame()
    onehot_encoded_cats = pd.DataFrame()
    for c in imputed_cat:
        if c in ordinal_cats:
            ordinal_cat, _ = handle_ordihot_encoding(imputed_cat[c])
            ordinal_encoded_cats = pd.concat(
                [ordinal_encoded_cats, ordinal_cat], axis=1
            )
        else:
            onehot_cat, _ = handle_ordihot_encoding(imputed_cat[c], e_type="one-hot")
            onehot_encoded_cats = pd.concat([onehot_encoded_cats, onehot_cat], axis=1)

    final_df = pd.concat(
        [scaled_num, ordinal_encoded_cats, onehot_encoded_cats], axis=1
    )
    X = handle_feature_selection(
        final_df, y, feature_selection_threshold, feature_selection_kbest
    )
    dump_data(
        pd.concat([X, y], axis=1), path=BASE_DATAPATH + "processed/" + filename
    ) if BASE_DATAPATH is not None and filename is not None else print(
        "Couldn't Save the Results, Please provide BASE_DATAPATH & filename"
    )
    return X, y
