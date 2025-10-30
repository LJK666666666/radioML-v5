#!/usr/bin/env python3
"""
GPR 去噪（滑动窗口版本，基于 efficient_gpr_per_sample_2022.py，使用马特恩核）
主要改进：
- 在大小为16（或8）个采样点的滑动窗口上进行GPR去噪
- 使用马特恩核(ν=3/2)替代RBF核，提供更好的平滑性和灵活性
- 尺度参数length_scale除以4处理（适配2022信道情况变化）
- 窗口重叠去噪，边界处理采用重叠平均
- 大幅减少计算复杂度：从O(n²)降低到O(w²)，其中w是窗口大小

马特恩核特性：
- ν=3/2: k(r) = (1 + √3*r/l) * exp(-√3*r/l)
- 相比RBF核，马特恩核在信号处理中提供更好的插值特性
- 一阶连续可微，适合时间序列去噪
"""

import time
from typing import Dict, Tuple, List, Optional
import numpy as np


# ----------------------------
# 核函数与GPR辅助
# ----------------------------

def calculate_power(i_component: np.ndarray, q_component: np.ndarray) -> float:
    return float(np.mean(i_component ** 2 + q_component ** 2))


def estimate_noise_std(signal_power: float, snr_db: float) -> float:
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / (snr_linear + 1)
    return float(np.sqrt(noise_power / 2))


def length_scale_from_snr(snr_db: float) -> float:
    """
    尺度参数，针对2022信道情况除以4处理
    """
    # return 5.0/4 if snr_db >= 0 else (5.0 - snr_db * 0.25)/4
    return 5.0/4

def matern_kernel_same_grid(n: int, length_scale: float, nu: float = 0.5) -> np.ndarray:
# def matern_kernel_same_grid(n: int, length_scale: float, nu: float = 1.5) -> np.ndarray:
    """
    构造马特恩核矩阵 (ν=3/2)

    马特恩核公式：k(r) = σ² * (1 + √3*r/l) * exp(-√3*r/l)
    其中 r = |i-j|, l = length_scale, σ² = 1

    Args:
        n: 矩阵大小
        length_scale: 长度尺度参数
        nu: 马特恩核参数 (默认1.5，即ν=3/2)

    Returns:
        K: 马特恩核矩阵 (n, n)
    """

    # 构造距离矩阵
    idx = np.arange(n, dtype=np.float64)
    distances = np.abs(idx[:, None] - idx[None, :])  # |i-j|

    # 马特恩核 ν=3/2: k(r) = (1 + √3*r/l) * exp(-√3*r/l)
    sqrt3 = np.sqrt(3.0)
    scaled_dist = sqrt3 * distances / max(length_scale, 1e-12)

    K = (1.0 + scaled_dist) * np.exp(-scaled_dist)

    return K


def rbf_kernel_same_grid(n: int, length_scale: float) -> np.ndarray:
    """
    构造RBF核矩阵（保留作为备选）
    """
    idx = np.arange(n, dtype=np.float64)
    d2 = (idx[:, None] - idx[None, :]) ** 2
    ls2 = (length_scale ** 2)
    K = np.exp(-0.5 * d2 / max(ls2, 1e-12))
    return K


def spectral_gp_denoise_same_inputs(
    eigvecs: np.ndarray,   # Q (w,w)
    eigvals: np.ndarray,   # Λ (w,)
    Y: np.ndarray,         # (w,m)
    noise_vars_cols: np.ndarray  # (m,) 每列对应的噪声方差
) -> np.ndarray:
    """
    谱域批处理：mean = Q @ [ (Λ/(Λ+σ_j^2)) * (Q^T Y[:,j]) ]_j
    """
    V = eigvecs.T @ Y           # (w,m)
    S = eigvals[:, None] / (eigvals[:, None] + noise_vars_cols[None, :])
    G = S * V
    MU = eigvecs @ G
    return MU


def sliding_window_gpr_denoise(
    signal: np.ndarray,        # (2, n) 或 (n, 2)
    snr_db: float,
    window_size: int = 16,
    overlap: int = 8,
    data_format_2016: bool = True,
    kernel_type: str = 'matern'  # 'matern' 或 'rbf'
) -> np.ndarray:
    """
    优化的滑动窗口GPR去噪单个信号

    Args:
        signal: 输入信号 (2, n) 或 (n, 2)
        snr_db: 信噪比
        window_size: 窗口大小（默认16）
        overlap: 窗口重叠大小（默认8）
        data_format_2016: 数据格式标志
        kernel_type: 核函数类型 ('matern' 或 'rbf')

    Returns:
        denoised_signal: 去噪后的信号，与输入同形状
    """
    if data_format_2016:
        # (2, n) 格式
        _, n = signal.shape
        i_signal = signal[0, :]
        q_signal = signal[1, :]
    else:
        # (n, 2) 格式
        n, _ = signal.shape
        i_signal = signal[:, 0]
        q_signal = signal[:, 1]

    # 如果序列太短，直接返回原信号
    if n < window_size:
        return signal

    # 计算信号功率用于噪声估计
    signal_power = calculate_power(i_signal, q_signal)
    noise_std = estimate_noise_std(signal_power, snr_db)
    noise_var = noise_std ** 2

    # 获取长度尺度并预计算窗口核矩阵
    ls = length_scale_from_snr(snr_db)

    # 根据核类型选择核函数
    if kernel_type.lower() == 'matern':
        K_window = matern_kernel_same_grid(window_size, ls)
    elif kernel_type.lower() == 'rbf':
        K_window = rbf_kernel_same_grid(window_size, ls)
    else:
        raise ValueError(f"不支持的核类型: {kernel_type}, 请选择 'matern' 或 'rbf'")

    eigvals, eigvecs = np.linalg.eigh(K_window)

    # 初始化输出
    denoised_i = np.zeros_like(i_signal)
    denoised_q = np.zeros_like(q_signal)
    weight_map = np.zeros(n)

    # 优化的滑动窗口：减少重叠，提高效率
    step_size = max(1, window_size - overlap)  # 确保步长至少为1

    # 主要窗口处理
    for start_idx in range(0, n - window_size + 1, step_size):
        end_idx = start_idx + window_size

        # 提取窗口数据
        i_window = i_signal[start_idx:end_idx]
        q_window = q_signal[start_idx:end_idx]

        # 构造Y矩阵并直接进行批处理
        Y_window = np.column_stack([i_window, q_window])  # (w, 2)
        noise_vars_window = np.array([noise_var, noise_var])

        # GPR去噪（向量化）
        denoised_window = spectral_gp_denoise_same_inputs(
            eigvecs, eigvals, Y_window, noise_vars_window
        )

        # 简化权重策略：均匀权重，只在边界处渐变
        window_weights = np.ones(window_size)
        if overlap > 0 and (start_idx > 0 or end_idx < n):
            # 边界渐变
            fade_len = min(overlap // 2, window_size // 8)
            if fade_len > 0:
                if start_idx > 0:  # 不是第一个窗口
                    window_weights[:fade_len] = np.linspace(0.3, 1.0, fade_len)
                if end_idx < n:  # 不是最后一个窗口
                    window_weights[-fade_len:] = np.linspace(1.0, 0.3, fade_len)

        # 累加
        denoised_i[start_idx:end_idx] += denoised_window[:, 0] * window_weights
        denoised_q[start_idx:end_idx] += denoised_window[:, 1] * window_weights
        weight_map[start_idx:end_idx] += window_weights

    # 归一化
    weight_map = np.maximum(weight_map, 1e-12)
    denoised_i /= weight_map
    denoised_q /= weight_map

    # 构造输出
    if data_format_2016:
        return np.stack([denoised_i, denoised_q], axis=0)
    else:
        return np.column_stack([denoised_i, denoised_q])


# ----------------------------
# 分组与主流程（滑动窗口版本）
# ----------------------------

def group_by_snr_and_length_adaptive(dataset: Dict[Tuple[str, int], np.ndarray],
                                   data_format_2016: bool) -> Dict[Tuple[int, int], List[Tuple[Tuple[str, int], np.ndarray]]]:
    """
    按 (snr, n) 分组，适配不同数据格式
    """
    groups: Dict[Tuple[int, int], List[Tuple[Tuple[str, int], np.ndarray]]] = {}
    for key, samples in dataset.items():
        mod, snr_db = key
        if len(samples) == 0:
            n = 0
        else:
            if data_format_2016:
                n = int(samples.shape[-1])
            else:
                n = int(samples.shape[1])
        gkey = (int(snr_db), n)
        groups.setdefault(gkey, []).append((key, samples))
    return groups


def apply_gpr_denoising_sliding_window_per_sample(
    dataset: Dict[Tuple[str, int], np.ndarray],
    window_size: int = 16,
    overlap: int = 8,
    kernel_type: str = 'matern',  # 'matern' 或 'rbf'
    batch_limit: int = 1024      # 控制单次处理的样本数
) -> Tuple[Dict[Tuple[str, int], np.ndarray], float]:
    """
    滑动窗口模式GPR去噪：在小窗口上进行GPR，减少计算复杂度

    Args:
        dataset: 数据集字典
        window_size: 滑动窗口大小（默认16）
        overlap: 窗口重叠大小（默认8）
        kernel_type: 核函数类型 ('matern' 或 'rbf')
        batch_limit: 批处理限制

    Returns:
        (denoised_dataset, total_time)
    """
    total_samples = sum(len(v) for v in dataset.values())
    processed = 0

    t0 = time.time()
    denoised_dataset: Dict[Tuple[str, int], np.ndarray] = {}

    print(f'开始滑动窗口GPR去噪（窗口大小={window_size}, 重叠={overlap}, 核类型={kernel_type}），总样本数: {total_samples}')

    # 检测数据格式
    first_key = next(iter(dataset.keys()))
    first_samples = dataset[first_key]
    if len(first_samples.shape) == 3:
        if first_samples.shape[1] == 2:  # (samples, 2, seq_len) - 2016格式
            data_format_2016 = True
            print("检测到2016数据格式: (samples, 2, seq_len)")
        elif first_samples.shape[2] == 2:  # (samples, seq_len, 2) - 2018格式
            data_format_2016 = False
            print("检测到2018数据格式: (samples, seq_len, 2)")
        else:
            raise ValueError(f"无法识别的数据格式: {first_samples.shape}")
    else:
        raise ValueError(f"期望3维数据，得到: {first_samples.shape}")

    # 按 (snr, n) 分组
    snr_groups = group_by_snr_and_length_adaptive(dataset, data_format_2016)

    for (snr_db, n), entries in sorted(snr_groups.items(), key=lambda x: x[0]):
        counts = [len(s) for _, s in entries]
        total_in_group = int(sum(counts))
        if total_in_group == 0 or n == 0:
            # 直接回填空数据
            for key, samples in entries:
                denoised_dataset[key] = samples
            continue

        # 检查窗口大小是否合适
        if n < window_size:
            print(f'  警告: SNR={snr_db}dB, n={n} < window_size={window_size}, 使用全序列去噪')
            # 对于太短的序列，回退到全序列GPR
            stacked = np.concatenate([s for _, s in entries], axis=0)
            ls = length_scale_from_snr(float(snr_db))

            # 根据核类型选择核函数
            if kernel_type.lower() == 'matern':
                K = matern_kernel_same_grid(n, ls)
            elif kernel_type.lower() == 'rbf':
                K = rbf_kernel_same_grid(n, ls)
            else:
                raise ValueError(f"不支持的核类型: {kernel_type}")

            eigvals, eigvecs = np.linalg.eigh(K)

            # 批量处理所有样本
            denoised_group = np.empty_like(stacked)
            M = total_in_group

            for i in range(M):
                if data_format_2016:
                    i_comp = stacked[i, 0, :]
                    q_comp = stacked[i, 1, :]
                else:
                    i_comp = stacked[i, :, 0]
                    q_comp = stacked[i, :, 1]

                pwr = calculate_power(i_comp, q_comp)
                noise_std = estimate_noise_std(pwr, float(snr_db))
                noise_var = noise_std ** 2

                # 单样本GPR
                Y_single = np.column_stack([i_comp, q_comp])  # (n, 2)
                noise_vars = np.array([noise_var, noise_var])

                denoised_single = spectral_gp_denoise_same_inputs(
                    eigvecs, eigvals, Y_single, noise_vars
                )

                if data_format_2016:
                    denoised_group[i, 0, :] = denoised_single[:, 0]
                    denoised_group[i, 1, :] = denoised_single[:, 1]
                else:
                    denoised_group[i, :, 0] = denoised_single[:, 0]
                    denoised_group[i, :, 1] = denoised_single[:, 1]

        else:
            print(f'- 处理 SNR={snr_db}dB, n={n}, 合计样本: {total_in_group}, 模块组合数: {len(entries)} [滑动窗口]')

            # 批量滑动窗口处理
            stacked = np.concatenate([s for _, s in entries], axis=0)
            denoised_group = np.empty_like(stacked)
            M = total_in_group

            # 分批处理样本
            for batch_start in range(0, M, batch_limit):
                batch_end = min(batch_start + batch_limit, M)

                for i in range(batch_start, batch_end):
                    if data_format_2016:
                        signal_sample = stacked[i]  # (2, n)
                    else:
                        signal_sample = stacked[i]  # (n, 2)

                    # 滑动窗口去噪
                    denoised_sample = sliding_window_gpr_denoise(
                        signal_sample, snr_db, window_size, overlap, data_format_2016, kernel_type
                    )
                    denoised_group[i] = denoised_sample

        # 拆回各键
        offset = 0
        for (key, samples) in entries:
            cnt = len(samples)
            if cnt == 0:
                denoised_dataset[key] = samples
                continue
            seg = denoised_group[offset:offset + cnt]
            denoised_dataset[key] = seg
            offset += cnt

        processed += total_in_group
        elapsed = time.time() - t0
        print(f'  已完成: {processed}/{total_samples} ({processed/max(total_samples,1)*100:.1f}%), 用时累计: {elapsed:.1f}s')

    total_time = time.time() - t0
    print(f'滑动窗口GPR去噪完成，总用时: {total_time:.2f} 秒')
    return denoised_dataset, total_time


def apply_sliding_window_gpr_denoising_per_sample(X_all, y_all, snr_values_all, mods=None,
                                                 window_size=16, overlap=8, kernel_type='matern'):
    """
    Apply sliding window GPR denoising using per-sample mode.

    Args:
        X_all: Input data array
        y_all: Labels (integer indices)
        snr_values_all: SNR values for each sample
        mods: List of modulation names (if None, will create generic names)
        window_size: 滑动窗口大小（默认16）
        overlap: 窗口重叠大小（默认8）
        kernel_type: 核函数类型 ('matern' 或 'rbf')

    Returns:
        denoised_X_all: 去噪后的数据数组
    """
    # Get modulation types from y_all
    unique_mod_indices = np.unique(y_all)

    # Use provided modulation names or create mock names
    if mods is not None and len(mods) > max(unique_mod_indices):
        mod_names = mods
    else:
        mod_names = [f"MOD{i:02d}" for i in range(max(unique_mod_indices) + 1)]

    # Reorganize data into the format expected by sliding window GPR
    dataset = {}

    for mod_idx in unique_mod_indices:
        mod_name = mod_names[mod_idx]
        mod_mask = (y_all == mod_idx)

        for snr_val in np.unique(snr_values_all[mod_mask]):
            combined_mask = mod_mask & (snr_values_all == snr_val)
            if np.sum(combined_mask) > 0:
                key = (mod_name, int(snr_val))
                dataset[key] = X_all[combined_mask]

    print(f"Reorganized data into {len(dataset)} (modulation, SNR) groups for sliding window GPR processing...")

    # Apply sliding window GPR denoising
    denoised_dataset, processing_time = apply_gpr_denoising_sliding_window_per_sample(
        dataset,
        window_size=window_size,
        overlap=overlap,
        kernel_type=kernel_type,
        batch_limit=1024
    )

    # Reorganize denoised data back to the original format
    denoised_X_all = np.zeros_like(X_all)

    for mod_idx in unique_mod_indices:
        mod_name = mod_names[mod_idx]
        mod_mask = (y_all == mod_idx)

        for snr_val in np.unique(snr_values_all[mod_mask]):
            combined_mask = mod_mask & (snr_values_all == snr_val)
            if np.sum(combined_mask) > 0:
                key = (mod_name, int(snr_val))
                if key in denoised_dataset:
                    denoised_X_all[combined_mask] = denoised_dataset[key]

    print(f"Sliding window GPR denoising completed in {processing_time:.2f} seconds")
    return denoised_X_all


def compare_window_sizes(X_sample, y_sample, snr_sample, mods,
                        window_sizes=[8, 16, 32], overlap_ratio=0.5, kernel_type='matern'):
    """
    比较不同窗口大小的去噪效果和性能

    Args:
        X_sample: 测试数据样本
        y_sample: 标签
        snr_sample: SNR值
        mods: 调制类型列表
        window_sizes: 要测试的窗口大小列表
        overlap_ratio: 重叠比例
        kernel_type: 核函数类型 ('matern' 或 'rbf')

    Returns:
        dict: 包含各窗口大小性能的字典
    """
    print(f"正在比较不同窗口大小的去噪效果（核类型：{kernel_type}）...")

    results = {}

    # 标准版本作为参考
    start_time = time.time()
    from efficient_gpr_per_sample_2022 import apply_efficient_gpr_denoising_per_sample
    X_reference = apply_efficient_gpr_denoising_per_sample(X_sample, y_sample, snr_sample, mods)
    reference_time = time.time() - start_time

    results['reference'] = {
        'time': reference_time,
        'denoised': X_reference
    }

    # 测试各种窗口大小
    for window_size in window_sizes:
        overlap = int(window_size * overlap_ratio)

        start_time = time.time()
        X_windowed = apply_sliding_window_gpr_denoising_per_sample(
            X_sample, y_sample, snr_sample, mods,
            window_size=window_size, overlap=overlap, kernel_type=kernel_type
        )
        windowed_time = time.time() - start_time

        # 计算与参考结果的差异
        mse_diff = np.mean((X_windowed - X_reference) ** 2)
        max_diff = np.max(np.abs(X_windowed - X_reference))
        speedup = reference_time / windowed_time if windowed_time > 0 else float('inf')

        results[f'window_{window_size}'] = {
            'time': windowed_time,
            'speedup': speedup,
            'mse_diff': mse_diff,
            'max_diff': max_diff,
            'denoised': X_windowed
        }

        print(f"窗口大小 {window_size}: 用时 {windowed_time:.3f}s, 加速比 {speedup:.2f}x, MSE差异 {mse_diff:.2e}")

    return results


# ----------------------------
# 测试和验证
# ----------------------------

if __name__ == "__main__":
    print("滑动窗口GPR去噪测试")

    # 创建测试数据
    np.random.seed(42)
    n_samples = 50
    seq_len = 128
    n_mods = 3

    # 模拟数据: (samples, 2, seq_len)
    X_test = np.random.randn(n_samples, 2, seq_len).astype(np.float32)
    y_test = np.random.randint(0, n_mods, n_samples)
    snr_test = np.random.choice([-10, 0, 10], n_samples)
    mods_test = ['BPSK', 'QPSK', '8PSK']

    print(f"测试数据: X={X_test.shape}, y={y_test.shape}, SNR={snr_test.shape}")

    # 窗口大小比较
    comparison = compare_window_sizes(X_test, y_test, snr_test, mods_test,
                                    window_sizes=[8, 16, 32], overlap_ratio=0.5, kernel_type='matern')

    print("\\n窗口大小比较完成！")

    # 显示最佳窗口大小
    best_window = None
    best_speedup = 0
    acceptable_mse = 1e-3

    for key, result in comparison.items():
        if key.startswith('window_'):
            if result['mse_diff'] < acceptable_mse and result['speedup'] > best_speedup:
                best_speedup = result['speedup']
                best_window = key

    if best_window:
        window_size = int(best_window.split('_')[1])
        print(f"推荐窗口大小: {window_size} (加速比: {best_speedup:.2f}x)")
    else:
        print("所有窗口大小都有较大误差，建议使用标准版本")