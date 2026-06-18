#%%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from typing import List

def plot_rmse(rmse_history: List[float], output_path: str = "rmse_history.png"):
    """RMSEの収束履歴をグラフにプロットして保存する。

    Args:
        rmse_history (List[float]): 各反復でのRMSEのリスト。
        output_path (str, optional): 保存する画像のパス。デフォルトは "rmse_history.png"。
    """
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, len(rmse_history) + 1), rmse_history, marker="o", linestyle="-")
    plt.title("ICP Registration RMSE Convergence")
    plt.xlabel("Iteration")
    plt.ylabel("RMSE (m)")
    plt.grid(True)
    plt.savefig(output_path)
    print(f"Saved RMSE plot to {output_path}", flush=True)


def plot_point_clouds(
    source: np.ndarray,
    target: np.ndarray,
    transformed: np.ndarray,
    output_path: str = "registration_result.png",
):
    """位置合わせ前後の点群をプロットして保存する。

    Args:
        source (np.ndarray): ソース点群。形状は (N, 3)。
        target (np.ndarray): ターゲット点群。形状は (M, 3)。
        transformed (np.ndarray): 位置合わせされたソース点群。形状は (N, 3)。
        output_path (str, optional): 保存する画像のパス。デフォルトは "registration_result.png"。
    """
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title("Before Registration")
    # 元データが4万点程度なので、間引きを少なくする（::100 -> ::5 に変更）
    src_viz = source[::5]
    tgt_viz = target[::5]
    plt.scatter(tgt_viz[:, 0], tgt_viz[:, 1], c="blue", s=1, label="Target", alpha=0.5)
    plt.scatter(src_viz[:, 0], src_viz[:, 1], c="red", s=1, label="Source", alpha=0.5)
    plt.legend()
    plt.axis("equal")

    plt.subplot(1, 2, 2)
    plt.title("After Registration")
    trans_viz = transformed[::5]
    plt.scatter(tgt_viz[:, 0], tgt_viz[:, 1], c="blue", s=1, label="Target", alpha=0.5)
    plt.scatter(
        trans_viz[:, 0],
        trans_viz[:, 1],
        c="red",
        s=1,
        label="Source Aligned",
        alpha=0.5,
    )
    plt.legend()
    plt.axis("equal")

    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved point cloud visualization to {output_path}", flush=True)
