from src.data_loader import load_data, dump_data
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
    f_regression,
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


def separate_X_y(data, target):
    df = pd.DataFrame(data)
    y = df[target].reset_index(drop=True)
    df = df.drop(columns=target).reset_index(drop=True)
    return (df, y)


def separate_num_cat(X, cat):
    return (X.drop(columns=cat), X[cat])


def drop_unecessary_cols(X, cols):
    X = pd.DataFrame(X, columns=X.columns)
    return X.drop(columns=cols)


def drop_duplicates(X):
    X = pd.DataFrame(X, columns=X.columns)
    return X.drop_duplicates().reset_index(drop=True)


def handle_imputation(df, strategy, imputer=None):
    if imputer is None:
        imputer = SimpleImputer(strategy=strategy)
        imputer.fit(df)
    imputed = pd.DataFrame(
        imputer.transform(df), columns=imputer.get_feature_names_out()
    )
    return (imputed, imputer)


def handle_ordihot_encoding(cat_series, e_type="ordinal", encoder=None):
    df = pd.DataFrame(cat_series)
    if encoder is None:
        if e_type == "ordinal":
            encoder = OrdinalEncoder()
        elif e_type == "one-hot":
            encoder = OneHotEncoder(sparse_output=False)
        else:
            raise ValueError("Invalid Encoding Type")
        encoder.fit(df)

    encoded = encoder.transform(df)
    encoded = pd.DataFrame(encoded, columns=encoder.get_feature_names_out())
    return (encoded, encoder)


def handle_label_encoding(cat_series, encoder=None):
    s = pd.Series(cat_series)
    if encoder is None:
        encoder = LabelEncoder()
        encoder.fit(s)

    encoded = encoder.transform(s)
    encoded = pd.Series(encoded)
    return (encoded, encoder)


def handle_scaling(df, s_type="standard", scaler=None):
    df = pd.DataFrame(df)
    if scaler is None:
        if s_type == "standard":
            scaler = StandardScaler()
        elif s_type == "minmax":
            scaler = MinMaxScaler()
        elif s_type == "robust":
            scaler = RobustScaler()
        else:
            raise ValueError("Invalid Scaling Type")
        scaler.fit(df)

    scaled = scaler.transform(df)
    scaled = pd.DataFrame(scaled, columns=scaler.get_feature_names_out())
    return (scaled, scaler)


def find_cats_in_data(data):
    categorical_cols = []
    for col, dtype in data.dtypes.items():
        if dtype == object or isinstance(dtype, pd.StringDtype):
            categorical_cols.append(col)
    return categorical_cols


def handle_feature_selection(X, y, threshold=None, k=None, score_func_type="f_classif"):
    score_func_types = {"f_classif": f_classif, "f_regression": f_regression}
    X = pd.DataFrame(X)
    if threshold != False:
        threshold_cutter = VarianceThreshold(threshold)
        X = pd.DataFrame(
            threshold_cutter.fit_transform(X),
            columns=threshold_cutter.get_feature_names_out(),
        )
    if k is not None:
        kbest_cutter = SelectKBest(score_func=score_func_types[score_func_type], k=k)
        X = pd.DataFrame(
            kbest_cutter.fit_transform(X, y),
            columns=kbest_cutter.get_feature_names_out(),
        )

    return X


def transformer_pipeline(
    data,
    BASE_DATAPATH=None,
    filename=None,
    target_col=None,
    drop=None,
    cats=None,
    ordinal_cats=None,
    feature_selection_threshold=0,
    feature_selection_kbest=None,
):
    drop = drop or []
    cats = cats or []
    ordinal_cats = ordinal_cats or []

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

    X = run_transformer_pipeline(
        X,
        y,
        cats,
        ordinal_cats,
        feature_selection_threshold,
        feature_selection_kbest,
        score_func_type="f_classif",
    )
    if BASE_DATAPATH is not None and filename is not None:
        dump_data(
            pd.concat([X, y], axis=1), path=BASE_DATAPATH + "processed/" + filename
        )
    else:
        print("Couldn't Save the Results, Please provide BASE_DATAPATH & filename")
    return X, y


def run_transformer_pipeline(
    X,
    y,
    categorical_cols,
    ordinal_cols,
    threshold=0,
    k=None,
    score_func_type="f_classif",
):
    score_func_types = {"f_classif": f_classif, "f_regression": f_regression}

    onehot_cols = [col for col in categorical_cols if col not in ordinal_cols]
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    numerical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="mean")),
            ("scale", StandardScaler()),
        ]
    )

    ordinal_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OrdinalEncoder()),
        ]
    )

    onehot_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", numerical_pipeline, numeric_cols),
            ("ordinal", ordinal_pipeline, ordinal_cols),
            ("onehot", onehot_pipeline, onehot_cols),
        ]
    )

    fs_steps = []
    if threshold:
        fs_steps.append(("variance_threshold", VarianceThreshold(threshold=threshold)))
    if k is not None:
        fs_steps.append(
            ("kbest", SelectKBest(score_func=score_func_types[score_func_type], k=k))
        )

    steps = [("preprocessor", preprocessor)]
    if fs_steps:
        steps.append(("feature_selection", Pipeline(fs_steps)))

    full_pipeline = Pipeline(steps)
    processed = full_pipeline.fit_transform(X, y)
    feature_names = full_pipeline.get_feature_names_out()

    return pd.DataFrame(processed, columns=feature_names)
