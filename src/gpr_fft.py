#!/usr/bin/env python3
"""
GPR 去噪（FFT 加速版本，修正版）

基于 efficient_gpr_per_sample.py，使用基于“周期化 (circulant) RBF 核”近似的频域滤波：
  K ≈ C，其中 C 为循环矩阵，C = Q Λ Q^T，Q 为 DFT 基，Λ_k = FFT(first_row)/n
这样：
  μ = K (K + σ² I)^(-1) y  ≈  IFFT( (Λ / (Λ + σ²)) * FFT(y) )

注意：
- 这是对真实 Toeplitz RBF 核的周期近似；边界存在 wrap-around 误差，可用 embedding 改进（此版本暂未实现）。
- 与精确特征分解版本相比，会引入可控近似误差；在 n 大时性能收益明显。
- 核特征值必须除以 n（之前常见错误是直接用 FFT 结果当作 Λ 会导致噪声权重失衡）。

主要优化点：
1. 循环核特征分解 O(n log n)
2. 批量列频域缩放 O(M n log n)
3. 噪声估计向量化
"""

from __future__ import annotations
import time
from typing import Dict, Tuple, List, Optional

import numpy as np


# =========================
# 核函数与辅助
# =========================

def calculate_power(i_component: np.ndarray, q_component: np.ndarray) -> float:
    return float(np.mean(i_component ** 2 + q_component ** 2))


def estimate_noise_std(signal_power: np.ndarray, snr_db: float | np.ndarray) -> np.ndarray:
    """
    支持标量或数组广播的噪声标准差估计：
    假设：SNR = signal_power / noise_power
    则 noise_power = signal_power / (SNR_linear + 1)
    噪声为复高斯 => 每个分量(I/Q)方差 = noise_power / 2
    """
    signal_power = np.asarray(signal_power, dtype=np.float64)
    snr_db = np.asarray(snr_db, dtype=np.float64)
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_power = signal_power / (snr_linear + 1.0)
    sigma2_component = noise_power / 2.0
    return np.sqrt(sigma2_component)


def length_scale_from_snr(snr_db: float) -> float:
    """与原实现保持一致：简单按 SNR 调整长度尺度"""
    return 5.0 if snr_db >= 0 else (5.0 - snr_db * 0.25)


def rbf_kernel_circulant_eigenvals(n: int,
                                   length_scale: float,
                                   jitter_rel: float = 1e-9) -> np.ndarray:
    """
    计算周期化 RBF 循环核矩阵的特征值 Λ。
    真实循环矩阵 C 的特征值：Λ = FFT(first_row)/n （必须除以 n）。

    first_row[i] = exp(-0.5 * d(i)^2 / l^2),  d(i)=min(i, n-i)

    为增强数值稳定性，对 Λ 加相对 jitter：Λ += jitter_rel * max(Λ)

    Returns:
        eigvals: shape (n,)  已包含 jitter
    """
    idx = np.arange(n)
    dist = np.minimum(idx, n - idx).astype(np.float64)
    ls2 = max(length_scale ** 2, 1e-12)
    first_row = np.exp(-0.5 * (dist ** 2) / ls2)
    eig = np.fft.fft(first_row)            # 复数（理论上实数）
    eig = np.real_if_close(eig, tol=1e3).real
    eig /= n                               # 关键：把 FFT 结果转成真正的特征值
    # 保障最小正定（避免极罕见的浮点负数）
    max_ev = eig.max()
    if max_ev <= 0:
        # 极端异常情况：退化
        eig = np.full_like(eig, 1e-12)
    else:
        eig += jitter_rel * max_ev
        eig = np.maximum(eig, max_ev * jitter_rel * 0.1)
    return eig


def fft_gp_denoise_circulant(
    eigenvals: np.ndarray,          # (n,)
    Y: np.ndarray,                  # (n, m)  time-major
    noise_vars_cols: np.ndarray     # (m,)
) -> np.ndarray:
    """
    频域批处理 GPR 后验均值（周期核近似）：
        μ̂_kj = Λ_k/(Λ_k + σ_j^2) * ŷ_kj
        μ = IFFT(μ̂)

    Args:
        eigenvals: 核特征值 (n,) （已经 /n 并加 jitter）
        Y: 输入信号矩阵 (n, m)
        noise_vars_cols: 每列噪声方差 (m,)

    Returns:
        posterior_mean: shape (n, m)
    """
    n, m = Y.shape
    Y_fft = np.fft.fft(Y, axis=0)  # (n, m)  未归一化正向 FFT
    # 构造传递函数
    # eigenvals[:,None] => (n,1); 噪声广播到 (n,m)
    transfer = eigenvals[:, None] / (eigenvals[:, None] + noise_vars_cols[None, :])
    result_fft = transfer * Y_fft
    posterior = np.fft.ifft(result_fft, axis=0).real  # IFFT 含 1/n
    return posterior


# =========================
# 分组
# =========================

def group_by_snr_and_length_adaptive_fft(
    dataset: Dict[Tuple[str, int], np.ndarray],
    data_format_2016: bool
) -> Dict[Tuple[int, int], List[Tuple[Tuple[str, int], np.ndarray]]]:
    """
    与原实现相同：按 (SNR, 序列长度 n) 分组，不泄露调制类别。
    """
    groups: Dict[Tuple[int, int], List[Tuple[Tuple[str, int], np.ndarray]]] = {}
    for key, samples in dataset.items():
        mod, snr_db = key
        if len(samples) == 0:
            n = 0
        else:
            n = int(samples.shape[-1] if data_format_2016 else samples.shape[1])
        groups.setdefault((int(snr_db), n), []).append((key, samples))
    return groups


# =========================
# 主流程
# =========================

def apply_gpr_denoising_fft_per_sample(
    dataset: Dict[Tuple[str, int], np.ndarray],
    batch_limit: int = 8192,
    jitter_rel: float = 1e-9,
    verbose: bool = True
) -> Tuple[Dict[Tuple[str, int], np.ndarray], float]:
    """
    FFT 加速（周期核近似）的 per-sample GPR 去噪。

    Args:
        dataset: {(mod, snr): array} 支持两种格式：
                 - 2016: (samples, 2, n)
                 - 2018: (samples, n, 2)
        batch_limit: 单批最大样本数（I/Q 展开后列翻倍）
        jitter_rel: 相对 jitter
        verbose: 是否打印进度

    Returns:
        (denoised_dataset, total_time)
    """
    total_samples = sum(len(v) for v in dataset.values())
    processed = 0
    t0 = time.time()
    denoised_dataset: Dict[Tuple[str, int], np.ndarray] = {}

    if verbose:
        print(f'开始 FFT 加速 GPR 去噪（分组: SNR + n），总样本数: {total_samples}')

    # 自动检测格式
    first_key = next(iter(dataset))
    first_samples = dataset[first_key]
    if first_samples.ndim != 3:
        raise ValueError(f"期望3维数据 (samples,2,n) 或 (samples,n,2)，得到: {first_samples.shape}")

    if first_samples.shape[1] == 2:
        data_format_2016 = True
        if verbose:
            print("检测到 2016 数据格式: (samples, 2, seq_len)")
    elif first_samples.shape[2] == 2:
        data_format_2016 = False
        if verbose:
            print("检测到 2018 数据格式: (samples, seq_len, 2)")
    else:
        raise ValueError(f"无法识别的数据格式: {first_samples.shape}")

    snr_groups = group_by_snr_and_length_adaptive_fft(dataset, data_format_2016)

    for (snr_db, n), entries in sorted(snr_groups.items(), key=lambda x: x[0]):
        counts = [len(s) for _, s in entries]
        total_in_group = int(sum(counts))
        if total_in_group == 0 or n == 0:
            for key, samples in entries:
                denoised_dataset[key] = samples
            continue

        stacked = np.concatenate([s for _, s in entries], axis=0)  # shape: (M, 2, n) 或 (M, n, 2)
        ls = length_scale_from_snr(float(snr_db))

        if verbose:
            print(f'- 处理 SNR={snr_db} dB, n={n}, 样本={total_in_group}, 组合数={len(entries)} [FFT]')

        # 特征值（含 /n + jitter）
        eigenvals = rbf_kernel_circulant_eigenvals(n, ls, jitter_rel=jitter_rel)

        # 计算每个样本功率（向量化）
        if data_format_2016:
            # (M, 2, n)
            powers = np.mean(stacked[:, 0, :] ** 2 + stacked[:, 1, :] ** 2, axis=1)
        else:
            # (M, n, 2)
            powers = np.mean(stacked[:, :, 0] ** 2 + stacked[:, :, 1] ** 2, axis=1)

        sigmas = estimate_noise_std(powers, float(snr_db))
        noise_vars_samples = sigmas ** 2  # (M,)

        denoised_group = np.empty_like(stacked)

        # 分批（沿样本维）
        M = total_in_group
        for batch_start in range(0, M, batch_limit):
            batch_end = min(batch_start + batch_limit, M)
            bsz = batch_end - batch_start

            # 准备 Y (n, 2*bsz)
            Y_batch = np.empty((n, bsz * 2), dtype=np.float64)
            if data_format_2016:
                # (bsz, 2, n)
                Y_batch[:, 0::2] = stacked[batch_start:batch_end, 0, :].T
                Y_batch[:, 1::2] = stacked[batch_start:batch_end, 1, :].T
            else:
                # (bsz, n, 2)
                Y_batch[:, 0::2] = stacked[batch_start:batch_end, :, 0].T
                Y_batch[:, 1::2] = stacked[batch_start:batch_end, :, 1].T

            noise_vars_batch = np.repeat(noise_vars_samples[batch_start:batch_end], 2)

            denoised_cols = fft_gp_denoise_circulant(eigenvals, Y_batch, noise_vars_batch)

            # 写回
            if data_format_2016:
                denoised_group[batch_start:batch_end, 0, :] = denoised_cols[:, 0::2].T
                denoised_group[batch_start:batch_end, 1, :] = denoised_cols[:, 1::2].T
            else:
                denoised_group[batch_start:batch_end, :, 0] = denoised_cols[:, 0::2].T
                denoised_group[batch_start:batch_end, :, 1] = denoised_cols[:, 1::2].T

        # 拆回
        offset = 0
        for key, samples in entries:
            cnt = len(samples)
            if cnt == 0:
                denoised_dataset[key] = samples
                continue
            denoised_dataset[key] = denoised_group[offset:offset + cnt]
            offset += cnt

        processed += total_in_group
        if verbose:
            elapsed = time.time() - t0
            pct = processed / max(total_samples, 1) * 100.0
            print(f'  已完成: {processed}/{total_samples} ({pct:.1f}%), 用时: {elapsed:.1f}s')

    total_time = time.time() - t0
    if verbose:
        print(f'FFT 加速 GPR 去噪完成，总用时: {total_time:.2f} 秒')
    return denoised_dataset, total_time


def apply_fft_gpr_denoising_per_sample(X_all,
                                       y_all,
                                       snr_values_all,
                                       mods: Optional[List[str]] = None,
                                       **fft_kwargs):
    """
    高层接口：输入整体数据，按 (mod, SNR) 重组，调用 FFT GPR 去噪，再还原顺序。

    Args:
        X_all: (N, 2, n) 或 (N, n, 2)
        y_all: (N,) 调制整型标签
        snr_values_all: (N,) SNR
        mods: 可选调制名字列表
        fft_kwargs: 透传给 apply_gpr_denoising_fft_per_sample (如 batch_limit, jitter_rel, verbose)

    Returns:
        denoised_X_all: 与 X_all 同形状
    """
    unique_mod_indices = np.unique(y_all)

    if mods is not None and len(mods) > int(unique_mod_indices.max()):
        mod_names = mods
    else:
        mod_names = [f"MOD{i:02d}" for i in range(int(unique_mod_indices.max()) + 1)]

    dataset: Dict[Tuple[str, int], np.ndarray] = {}
    for mod_idx in unique_mod_indices:
        mod_name = mod_names[int(mod_idx)]
        mod_mask = (y_all == mod_idx)
        snrs_mod = snr_values_all[mod_mask]
        for snr_val in np.unique(snrs_mod):
            mask = mod_mask & (snr_values_all == snr_val)
            if np.any(mask):
                dataset[(mod_name, int(snr_val))] = X_all[mask]

    if fft_kwargs.get("verbose", True):
        print(f"重组得到 {len(dataset)} 个 (mod, SNR) 分组用于 FFT GPR 处理...")

    denoised_dataset, processing_time = apply_gpr_denoising_fft_per_sample(dataset, **fft_kwargs)

    denoised_X_all = np.zeros_like(X_all)
    for mod_idx in unique_mod_indices:
        mod_name = mod_names[int(mod_idx)]
        mod_mask = (y_all == mod_idx)
        for snr_val in np.unique(snr_values_all[mod_mask]):
            mask = mod_mask & (snr_values_all == snr_val)
            key = (mod_name, int(snr_val))
            if key in denoised_dataset:
                denoised_X_all[mask] = denoised_dataset[key]

    if fft_kwargs.get("verbose", True):
        print(f"FFT GPR 去噪完成，总用时: {processing_time:.2f} 秒")
    return denoised_X_all


def compare_fft_vs_standard_gpr(X_sample,
                                y_sample,
                                snr_sample,
                                mods: List[str],
                                rel_mse_tol: float = 1e-3,
                                verbose: bool = True,
                                **fft_kwargs):
    """
    对比 FFT 周期近似版本与精确特征分解版本（efficient_gpr_per_sample）的结果与时间。

    Args:
        rel_mse_tol: 相对 MSE 容忍阈值
        fft_kwargs: 传给 FFT 版本的额外参数

    Returns:
        dict: 统计信息
    """
    if verbose:
        print("正在比较 FFT 周期近似 VS 精确谱分解 GPR ...")

    # FFT
    t0 = time.time()
    X_fft = apply_fft_gpr_denoising_per_sample(X_sample, y_sample, snr_sample, mods, verbose=False, **fft_kwargs)
    fft_time = time.time() - t0

    # 精确
    t0 = time.time()
    from efficient_gpr_per_sample import apply_efficient_gpr_denoising_per_sample
    X_exact = apply_efficient_gpr_denoising_per_sample(X_sample, y_sample, snr_sample, mods)
    exact_time = time.time() - t0

    diff = X_fft - X_exact
    mse_abs = float(np.mean(diff ** 2))
    ref_energy = float(np.mean(X_exact ** 2)) + 1e-12
    rel_mse = mse_abs / ref_energy
    max_abs = float(np.max(np.abs(diff)))
    speedup = exact_time / fft_time if fft_time > 0 else float('inf')

    if verbose:
        print("性能/精度比较：")
        print(f"  FFT时间:    {fft_time:.4f} s")
        print(f"  精确时间:    {exact_time:.4f} s")
        print(f"  加速比:      {speedup:.2f}x")
        print(f"  绝对MSE:     {mse_abs:.3e}")
        print(f"  相对MSE:     {rel_mse:.3e}")
        print(f"  最大绝对差:  {max_abs:.3e}")
        if rel_mse < rel_mse_tol:
            print(f"✅ 相对MSE < {rel_mse_tol:.1e}，近似精度可接受")
        else:
            print(f"⚠️  相对MSE 超过阈值 {rel_mse_tol:.1e}，可考虑 embedding 或使用精确版")

    return {
        "fft_time": fft_time,
        "exact_time": exact_time,
        "speedup": speedup,
        "mse_abs": mse_abs,
        "rel_mse": rel_mse,
        "max_abs_diff": max_abs,
        "fft_denoised": X_fft,
        "exact_denoised": X_exact
    }


# =========================
# 自测
# =========================

if __name__ == "__main__":
    print("FFT 周期核近似 GPR 去噪 - 自测 (修正版)")
    np.random.seed(42)
    n_samples = 120
    seq_len = 256
    n_mods = 4

    # 构造 2016 格式数据 (samples, 2, n)
    X_test = np.random.randn(n_samples, 2, seq_len).astype(np.float32)
    y_test = np.random.randint(0, n_mods, size=n_samples)
    snr_test = np.random.choice([-6, 0, 8, 12], size=n_samples)
    mods_test = ['BPSK', 'QPSK', '8PSK', '16QAM']

    print(f"测试数据形状: X={X_test.shape}, y={y_test.shape}, SNR={snr_test.shape}")

    stats = compare_fft_vs_standard_gpr(
        X_test, y_test, snr_test, mods_test,
        rel_mse_tol=5e-3,
        batch_limit=4096,
        jitter_rel=1e-9,
        verbose=True
    )

    print("\n自测完成。")
    print(f"最终加速比: {stats['speedup']:.2f}x  相对MSE: {stats['rel_mse']:.2e}")