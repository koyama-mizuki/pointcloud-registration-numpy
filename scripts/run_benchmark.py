#%%
import sys
import time
from pathlib import Path
import numpy as np

# プロジェクトルートをPYTHONPATHに追加
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.io import read_point_cloud
from src.registration import find_nearest_neighbors_hash

def find_nearest_neighbors_naive(src: np.ndarray, dst: np.ndarray) -> tuple:
    """単純なループによるO(N^2)の最近傍探索（メモリ爆発を防ぐため1点ずつ計算）"""
    N = src.shape[0]
    matched_dst = np.zeros_like(src)
    distances = np.zeros(N, dtype=np.float32)

    for i in range(N):
        # dstの全点との距離の2乗を計算
        dist_sq = np.sum((dst - src[i])**2, axis=1)
        min_idx = np.argmin(dist_sq)
        matched_dst[i] = dst[min_idx]
        distances[i] = np.sqrt(dist_sq[min_idx])

    return matched_dst, distances

def main():
    source_path = "data/bunny045.txt"
    target_path = "data/bunny000.txt"
    
    print("Loading point clouds for benchmark...")
    try:
        src = read_point_cloud(source_path)
        dst = read_point_cloud(target_path)
    except Exception as e:
        print("Error loading point clouds. Please check the data/ directory.")
        return
        
    print(f"Points: src={src.shape[0]}, dst={dst.shape[0]}")
    print("=" * 50)
    
    # --- 1. 空間ハッシュ法（高速版） ---
    print("\n[1] 空間ハッシュ法 (Spatial Hashing) で実行中...")
    start_time = time.time()
    _, _ = find_nearest_neighbors_hash(src, dst, voxel_size=0.02)
    hash_time = time.time() - start_time
    print(f"-> 完了時間: {hash_time:.4f} 秒")
    
    # --- 2. ナイーブ法（遅い版） ---
    print("\n[2] ナイーブな総当たり法 (O(N^2)) で実行中... (数十秒かかります)")
    start_time = time.time()
    _, _ = find_nearest_neighbors_naive(src, dst)
    naive_time = time.time() - start_time
    print(f"-> 完了時間: {naive_time:.4f} 秒")
    
    print("=" * 50)
    print(f"【結果】空間ハッシュ法はナイーブ法より約 {naive_time / hash_time:.1f} 倍高速！")

if __name__ == "__main__":
    main()
