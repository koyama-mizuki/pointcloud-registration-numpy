#%%
import numpy as np

def read_point_cloud(filepath: str) -> np.ndarray:
    """点群データを読み込み float32 にしてメモリを節約する。

    Args:
        filepath (str): 読み込む点群データ(.txt)のファイルパス。

    Returns:
        np.ndarray: 読み込んだ点群データ。形状は (N, 3)。
    """
    data = np.loadtxt(filepath, usecols=(0, 1, 2)).astype(np.float32)
    return data
