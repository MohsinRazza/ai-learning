import pandas as pd
def load_data(path):
    return pd.read_csv(path,na_values=["?","N/A","NA",None,"Unknown","Missing"])

def dump_data(data,path):
    return data.to_csv(path,index=False)