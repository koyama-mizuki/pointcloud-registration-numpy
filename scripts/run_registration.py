#%%
import sys
from pathlib import Path
import numpy as np

# プロジェクトルートをPYTHONPATHに追加
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.io import read_point_cloud
from src.registration import icp, find_nearest_neighbors_hash
from src.visualization import plot_rmse, plot_point_clouds

def main():
    """メイン実行関数。点群を読み込み、ICPを実行し、結果を保存する。"""
    source_path = "data/bunny045.txt"
    target_path = "data/bunny000.txt"
    output_rmse_path = "results/rmse_history.png"
    output_result_path = "results/registration_result.png"

    print("Loading point clouds...", flush=True)
    try:
        source_pc = read_point_cloud(source_path)
        target_pc = read_point_cloud(target_path)
    except Exception as e:
        print(f"Failed to load point clouds: {e}", flush=True)
        print("Please make sure point cloud data is placed in the 'data/' directory.")
        return

    print("Starting ICP registration...", flush=True)
    # スタンフォード・バニーはスケールが小さいため（0.15m程度）、ダウンサンプルサイズ等を小さく調整します
    R, t, rmse_history = icp(
        source_pc, target_pc, max_iters=100, tolerance=1e-6, downsample_size=0.005
    )

    print(
        "Applying transformation to full point cloud and calculating exact final RMSE using Spatial Hashing (approx a few seconds)...",
        flush=True,
    )
    source_aligned = np.dot(source_pc, R.T) + t

    # バニーのスケールに合わせて空間ハッシュのボクセルサイズも調整
    _, distances_full = find_nearest_neighbors_hash(
        source_aligned, target_pc, voxel_size=0.02
    )

    distance_threshold = 0.02
    valid_distances = distances_full[distances_full < distance_threshold]
    final_rmse = np.sqrt(np.mean(valid_distances**2))

    plot_rmse(rmse_history, output_rmse_path)
    plot_point_clouds(source_pc, target_pc, source_aligned, output_result_path)

    print(f"Final RMSE (Full Point Cloud): {final_rmse:.6f} m", flush=True)


if __name__ == "__main__":
    main()
