#%%
import numpy as np
from typing import Tuple, List

def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """ボクセルグリッドフィルタを用いて点群をダウンサンプリングする。

    Args:
        points (np.ndarray): 入力点群データ。形状は (N, 3)。
        voxel_size (float): ボクセルのサイズ（単位はメートルなど座標系に依存）。

    Returns:
        np.ndarray: ダウンサンプリングされた点群データ。
    """
    voxel_indices = np.floor(points / voxel_size).astype(np.int32)
    _, unique_indices = np.unique(voxel_indices, axis=0, return_index=True)
    downsampled = points[unique_indices]
    return downsampled


def build_voxel_grid(points: np.ndarray, voxel_size: float) -> dict:
    """点群をボクセルサイズで分割し、空間ハッシュ辞書を作成する。

    Args:
        points (np.ndarray): ターゲット点群。形状は (M, 3)。
        voxel_size (float): ボクセルサイズ。

    Returns:
        dict: ボクセルのインデックス(tuple)をキーとし、点群の座標(np.ndarray)のリストを値とする辞書。
    """
    voxel_indices = np.floor(points / voxel_size).astype(np.int32)
    grid = {}
    for i in range(len(points)):
        v_idx = tuple(voxel_indices[i])
        if v_idx not in grid:
            grid[v_idx] = []
        grid[v_idx].append(points[i])

    for k in grid.keys():
        grid[k] = np.array(grid[k], dtype=np.float32)

    return grid


def find_nearest_neighbors_hash(
    src: np.ndarray, dst: np.ndarray, voxel_size: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """空間ハッシュ（ボクセルグリッド）を用いて超高速な最近傍探索を行う。

    Args:
        src (np.ndarray): 変換元の点群データ。形状は (N, 3)。
        dst (np.ndarray): 変換先の点群データ。形状は (M, 3)。
        voxel_size (float): ハッシュ化の解像度。探索範囲にもなる。

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - np.ndarray: srcの各点に最も近いdstの点。形状は (N, 3)。
            - np.ndarray: srcの各点と最も近いdstの点との距離。形状は (N,)。
    """
    N = src.shape[0]
    matched_dst = np.zeros_like(src)
    distances = np.full(N, np.inf, dtype=np.float32)

    # dstの空間ハッシュ辞書を構築
    dst_grid = build_voxel_grid(dst, voxel_size)

    # 周囲27ボクセルを探索するためのオフセット
    offsets = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3)

    # srcをボクセル化し、同じボクセルにいる点群をまとめる
    src_voxels = np.floor(src / voxel_size).astype(np.int32)

    # np.lexsortでZ, Y, Xの順にソートし、連続する同じボクセルのインデックスを取得
    sorted_idx = np.lexsort((src_voxels[:, 2], src_voxels[:, 1], src_voxels[:, 0]))
    sorted_src = src[sorted_idx]
    sorted_src_voxels = src_voxels[sorted_idx]

    # ボクセルが変わる境界インデックスを取得
    diffs = np.any(sorted_src_voxels[1:] != sorted_src_voxels[:-1], axis=1)
    split_indices = np.nonzero(diffs)[0] + 1

    grouped_src = np.split(sorted_src, split_indices)
    unique_src_voxels = sorted_src_voxels[np.insert(split_indices, 0, 0)]

    grouped_matched_dst = []
    grouped_distances = []

    for v_src, src_chunk in zip(unique_src_voxels, grouped_src):
        # ターゲットの周囲27ボクセルから候補点を収集
        tgt_candidates = []
        for offset in offsets:
            v_neighbor = tuple(v_src + offset)
            if v_neighbor in dst_grid:
                tgt_candidates.append(dst_grid[v_neighbor])

        if len(tgt_candidates) > 0:
            tgt_chunk = np.concatenate(tgt_candidates, axis=0)

            # src_chunk (k, 3) と tgt_chunk (m, 3) で距離計算
            dist_sq = (src_chunk[:, 0:1] - tgt_chunk[:, 0]) ** 2
            dist_sq += (src_chunk[:, 1:2] - tgt_chunk[:, 1]) ** 2
            dist_sq += (src_chunk[:, 2:3] - tgt_chunk[:, 2]) ** 2

            min_indices = np.argmin(dist_sq, axis=1)
            grouped_matched_dst.append(tgt_chunk[min_indices])
            grouped_distances.append(np.sqrt(np.min(dist_sq, axis=1)))
        else:
            # 探索範囲内にターゲット点が存在しない場合
            grouped_matched_dst.append(np.zeros_like(src_chunk))
            grouped_distances.append(np.full(len(src_chunk), np.inf, dtype=np.float32))

    # グループごとの結果を結合し、元の順序に戻す
    matched_dst_sorted = np.concatenate(grouped_matched_dst, axis=0)
    distances_sorted = np.concatenate(grouped_distances, axis=0)

    # ソートの逆変換
    inverse_idx = np.argsort(sorted_idx)
    matched_dst = matched_dst_sorted[inverse_idx]
    distances = distances_sorted[inverse_idx]

    return matched_dst, distances


def align_pca_robust(
    src_down: np.ndarray, tgt_down: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """PCAで軸を合わせつつ、180度反転の罠を全てテストして最良の初期位置を見つける。

    Args:
        src_down (np.ndarray): ダウンサンプリングされたソース点群。形状は (N, 3)。
        tgt_down (np.ndarray): ダウンサンプリングされたターゲット点群。形状は (M, 3)。

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - np.ndarray: 最適な初期回転行列。形状は (3, 3)。
            - np.ndarray: 最適な初期並進ベクトル。形状は (3,)。
    """
    src_mean = np.mean(src_down, axis=0)
    tgt_mean = np.mean(tgt_down, axis=0)

    src_c = src_down - src_mean
    tgt_c = tgt_down - tgt_mean

    C_src = np.dot(src_c.T, src_c)
    C_tgt = np.dot(tgt_c.T, tgt_c)

    U_src, _, _ = np.linalg.svd(C_src)
    U_tgt, _, _ = np.linalg.svd(C_tgt)

    best_rmse = float("inf")
    best_R = np.eye(3)
    best_t = np.zeros(3)

    # 主成分の軸の向きは任意なので、180度反転の4パターンを全て試す
    rotations = [
        np.eye(3),
        np.diag([1, -1, -1]),
        np.diag([-1, 1, -1]),
        np.diag([-1, -1, 1]),
    ]

    # 高速テスト用にさらに点群を間引く
    src_test = src_down[::10]
    tgt_test = tgt_down[::10]

    for R_flip in rotations:
        U_tgt_flipped = np.dot(U_tgt, R_flip)
        R_test = np.dot(U_tgt_flipped, U_src.T)

        # 鏡像反転を防止
        if np.linalg.det(R_test) < 0:
            U_tgt_flipped[:, 2] *= -1
            R_test = np.dot(U_tgt_flipped, U_src.T)

        t_test = tgt_mean - np.dot(R_test, src_mean)

        # テスト用の粗い点群でRMSEをざっくり評価
        src_aligned = np.dot(src_test, R_test.T) + t_test
        _, dists = find_nearest_neighbors_hash(src_aligned, tgt_test, voxel_size=2.0)

        valid = dists < 1.0
        if np.sum(valid) == 0:
            continue
        rmse = np.sqrt(np.mean(dists[valid] ** 2))

        if rmse < best_rmse:
            best_rmse = rmse
            best_R = R_test
            best_t = t_test

    return best_R, best_t


def compute_transformation(
    src: np.ndarray, dst: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """2つの対応する点群間の剛体変換(R, t)を計算する。

    Args:
        src (np.ndarray): 変換元の点群。形状は (N, 3)。
        dst (np.ndarray): 対応する変換先の点群。形状は (N, 3)。

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - np.ndarray: 回転行列。形状は (3, 3)。
            - np.ndarray: 並進ベクトル。形状は (3,)。
    """
    centroid_src = np.mean(src, axis=0)
    centroid_dst = np.mean(dst, axis=0)

    src_centered = src - centroid_src
    dst_centered = dst - centroid_dst

    W = np.dot(dst_centered.T, src_centered)
    U, _, Vt = np.linalg.svd(W)
    R = np.dot(U, Vt)

    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = np.dot(U, Vt)

    t = centroid_dst - np.dot(R, centroid_src)
    return R, t


def icp(
    source: np.ndarray,
    target: np.ndarray,
    max_iters: int = 100,
    tolerance: float = 1e-6,
    downsample_size: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Iterative Closest Point (ICP) アルゴリズムによる点群の位置合わせを行う。

    Args:
        source (np.ndarray): 動かすソース点群。形状は (N, 3)。
        target (np.ndarray): 固定されたターゲット点群。形状は (M, 3)。
        max_iters (int, optional): 最大反復回数。デフォルトは100。
        tolerance (float, optional): 収束判定の許容誤差。デフォルトは1e-6。
        downsample_size (float, optional): ダウンサンプリングのボクセルサイズ。デフォルトは0.1。

    Returns:
        Tuple[np.ndarray, np.ndarray, List[float]]:
            - np.ndarray: 最終的な回転行列。形状は (3, 3)。
            - np.ndarray: 最終的な並進ベクトル。形状は (3,)。
            - List[float]: 各反復でのRMSEの履歴。
    """
    # 収束までの反復計算はダウンサンプリングされた点群で行うことで大幅に高速化
    src_down = voxel_downsample(source, downsample_size)
    tgt_down = voxel_downsample(target, downsample_size)

    print(
        f"Original points: {source.shape[0]} (src), {target.shape[0]} (tgt)", flush=True
    )
    print(
        f"Downsampled points: {src_down.shape[0]} (src), {tgt_down.shape[0]} (tgt)",
        flush=True,
    )

    print("Performing robust PCA initial alignment...", flush=True)
    R_init, t_init = align_pca_robust(src_down, tgt_down)

    R_total = R_init.copy()
    t_total = t_init.copy()

    src_current = np.dot(src_down, R_total.T) + t_total
    rmse_history = []
    prev_error = float("inf")

    for i in range(max_iters):
        # 距離の閾値を動的に変更（最初は広く拾い、徐々に厳しくしてノイズを弾く）
        distance_threshold = max(0.5, 2.0 * (0.9**i))

        # ダウンサンプリングされた点群同士で厳密に対応点探索（非常に高速）
        matched_dst, distances = find_nearest_neighbors_hash(
            src_current, tgt_down, voxel_size=0.5
        )

        # 外れ値（距離が大きすぎるペア）を除外し、動いた物体の影響を排除
        valid_indices = distances < distance_threshold
        valid_src = src_current[valid_indices]
        valid_dst = matched_dst[valid_indices]

        R, t = compute_transformation(valid_src, valid_dst)

        R_total = np.dot(R, R_total)
        t_total = np.dot(R, t_total) + t
        src_current = np.dot(src_current, R.T) + t

        rmse = np.sqrt(np.mean(distances[valid_indices] ** 2))
        rmse_history.append(float(rmse))

        print(f"Iteration {i+1}: RMSE = {rmse:.6f} m", flush=True)

        if abs(prev_error - rmse) < tolerance:
            print("Converged!", flush=True)
            break
        prev_error = rmse

    return R_total, t_total, rmse_history
