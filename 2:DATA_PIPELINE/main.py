from src.preprocessing import transformer_pipeline

BASE_DATAPATH = "./2:DATA_PIPELINE/data/"

X, y = transformer_pipeline(
    BASE_DATAPATH,
    filename="adult.csv",
    target_col="income",
    drop=["education", "fnlwgt"],
    ordinal_cats=["occupation", "workclass"],
    feature_selection_threshold=0,
)

print(X)