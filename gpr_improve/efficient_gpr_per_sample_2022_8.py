# GPR 去噪（仅按SNR分组，per-sample谱分解提速）
# 主要优化：
# - 仅按 SNR 与 n 分组，先对无噪声核 K 做一次特征分解；对不同样本噪声用谱域缩放 Λ/(Λ+σ²) 批量计算
# - 结果按原始 (mod, snr) 键拆回，保持每键内样本顺序不变

import time
from typing import Dict, Tuple, List

import numpy as np


# ----------------------------
# 核函数与GPR辅助
# ----------------------------

def calculate_power(i_component: np.ndarray, q_component: np.ndarray) -> float:
    return float(np.mean(i_component ** 2 + q_component ** 2))


def estimate_noise_std(signal_power: float, snr_db: float) -> float:
    # snr_linear = 10 ** (snr_db / 10)
    snr_linear = 10 ** (snr_db / 20)
    noise_power = signal_power / (snr_linear + 1)
    return float(np.sqrt(noise_power / 2))


def length_scale_from_snr(snr_db: float) -> float:
    # return 5.0/4 
    # return 5.0/4 if snr_db >= 0 else (5.0 - snr_db * 0.25)/4
    return 5.0 if snr_db >= 0 else (5.0 - snr_db * 0.25)
    # return 5.0 if snr_db >= 0 else max(1.0, 5.0 + snr_db * 0.25)
    # return 5.0


def rbf_kernel_same_grid(n: int, length_scale: float) -> np.ndarray:
    # X = [[0],[1],...,[n-1]]
    idx = np.arange(n, dtype=np.float64)
    # (i-j)^2 矩阵
    d2 = (idx[:, None] - idx[None, :]) ** 2
    ls2 = (length_scale ** 2)
    K = np.exp(-0.5 * d2 / max(ls2, 1e-12))
    return K

def matern_kernel_same_grid(n: int, length_scale: float, nu: float = 0.5) -> np.ndarray:
    """
    构造马特恩核矩阵

    Args:
        n: 矩阵大小
        length_scale: 长度尺度参数
        nu: 马特恩核参数 (0.5, 1.5, 2.5等)

    Returns:
        K: 马特恩核矩阵 (n, n)
    """
    # 构造距离矩阵
    idx = np.arange(n, dtype=np.float64)
    distances = np.abs(idx[:, None] - idx[None, :])  # |i-j|

    if nu == 0.5:
        # 马特恩核 ν=1/2: k(r) = exp(-r/l)
        scaled_dist = distances / max(length_scale, 1e-12)
        K = np.exp(-scaled_dist)
    elif nu == 1.5:
        # 马特恩核 ν=3/2: k(r) = (1 + √3*r/l) * exp(-√3*r/l)
        sqrt3 = np.sqrt(3.0)
        scaled_dist = sqrt3 * distances / max(length_scale, 1e-12)
        K = (1.0 + scaled_dist) * np.exp(-scaled_dist)
    elif nu == 2.5:
        # 马特恩核 ν=5/2: k(r) = (1 + √5*r/l + 5*r²/(3*l²)) * exp(-√5*r/l)
        sqrt5 = np.sqrt(5.0)
        scaled_dist = sqrt5 * distances / max(length_scale, 1e-12)
        K = (1.0 + scaled_dist + (5.0/3.0) * scaled_dist**2) * np.exp(-scaled_dist)
    else:
        raise NotImplementedError(f"不支持的马特恩核参数 ν={nu}，支持的值: 0.5, 1.5, 2.5")

    return K


def composite_kernel_same_grid(n: int, length_scale: float, weights: list = [0.5, 0.5]) -> np.ndarray:
    """
    构造复合核矩阵：RBF核 + 马特恩核(ν=1/2) 的加权组合

    复合核公式：k_composite(r) = w1 * k_RBF(r) + w2 * k_Matern(r)
    其中：
    - k_RBF(r) = exp(-0.5*r²/l²)
    - k_Matern(r, ν=1/2) = exp(-r/l)

    Args:
        n: 矩阵大小
        length_scale: 长度尺度参数
        weights: 权重列表 [w_rbf, w_matern]，默认[0.5, 0.5]

    Returns:
        K: 复合核矩阵 (n, n)
    """
    if len(weights) != 2:
        raise ValueError("权重列表必须包含两个元素: [w_rbf, w_matern]")

    w_rbf, w_matern = weights

    # 构造RBF核
    K_rbf = rbf_kernel_same_grid(n, length_scale)

    # 构造马特恩核(ν=1/2)
    K_matern = matern_kernel_same_grid(n, length_scale, nu=0.5)

    # 加权组合
    K_composite = w_rbf * K_rbf + w_matern * K_matern

    return K_composite


def spectral_gp_denoise_same_inputs(
    eigvecs: np.ndarray,   # Q (n,n)
    eigvals: np.ndarray,   # Λ (n,)
    Y: np.ndarray,         # (n,m)
    noise_vars_cols: np.ndarray  # (m,) 每列对应的噪声方差
) -> np.ndarray:
    """
    谱域批处理：mean = Q @ [ (Λ/(Λ+σ_j^2)) * (Q^T Y[:,j]) ]_j
    可同时处理每列具有不同σ²的情形（per-sample）。
    """
    V = eigvecs.T @ Y           # (n,m)
    # 构造缩放矩阵 S = Λ/(Λ+σ²) 做广播
    S = eigvals[:, None] / (eigvals[:, None] + noise_vars_cols[None, :])
    G = S * V
    MU = eigvecs @ G
    return MU


# ----------------------------
# 分组与主流程（按 SNR + n 分组）
# ----------------------------

def group_by_snr_and_length_adaptive(dataset: Dict[Tuple[str, int], np.ndarray],
                                   data_format_2016: bool) -> Dict[Tuple[int, int], List[Tuple[Tuple[str, int], np.ndarray]]]:
    """
    按 (snr, n) 分组，适配不同数据格式，不按调制类型分组，避免泄露调制信息。
    返回: {(snr, n): [(key=(mod,snr), samples), ...], ...}

    Args:
        dataset: 数据集字典
        data_format_2016: True表示2016格式(samples, 2, seq_len)，False表示2018格式(samples, seq_len, 2)
    """
    groups: Dict[Tuple[int, int], List[Tuple[Tuple[str, int], np.ndarray]]] = {}
    for key, samples in dataset.items():
        mod, snr_db = key
        if len(samples) == 0:
            # 仍放入其组，后续直接原样回填
            n = 0
        else:
            if data_format_2016:
                # 2016格式: (samples, 2, seq_len) -> 序列长度是最后一维
                n = int(samples.shape[-1])
            else:
                # 2018格式: (samples, seq_len, 2) -> 序列长度是第二维
                n = int(samples.shape[1])
        gkey = (int(snr_db), n)
        groups.setdefault(gkey, []).append((key, samples))
    return groups


def group_by_snr_and_length(dataset: Dict[Tuple[str, int], np.ndarray]) -> Dict[Tuple[int, int], List[Tuple[Tuple[str, int], np.ndarray]]]:
    """
    按 (snr, n) 分组，不按调制类型分组，避免泄露调制信息。
    返回: {(snr, n): [(key=(mod,snr), samples), ...], ...}
    """
    groups: Dict[Tuple[int, int], List[Tuple[Tuple[str, int], np.ndarray]]] = {}
    for key, samples in dataset.items():
        mod, snr_db = key
        if len(samples) == 0:
            # 仍放入其组，后续直接原样回填
            n = 0
        else:
            n = int(samples.shape[-1])
        gkey = (int(snr_db), n)
        groups.setdefault(gkey, []).append((key, samples))
    return groups


def apply_gpr_denoising_efficient_per_sample(
    dataset: Dict[Tuple[str, int], np.ndarray],
    # kernel_type: str = 'matern',  # 'matern' 或 'rbf' 或 'composite'
    kernel_type: str = 'rbf',  # 'matern' 或 'rbf' 或 'composite'
    # kernel_type: str = 'composite',  # 'matern' 或 'rbf' 或 'composite'
    batch_limit: int = 4096      # 控制单次列数，防止极端情况下内存峰值
) -> Tuple[Dict[Tuple[str, int], np.ndarray], float]:
    """
    per-sample模式GPR去噪：谱分解一次，样本级噪声方差 σ_i^2 用谱域缩放
    返回 (denoised_dataset, total_time)

    支持两种数据格式：
    - 2016格式: dataset[key] 形状: (num_samples, 2, n)
    - 2018格式: dataset[key] 形状: (num_samples, n, 2)

    Args:
        dataset: 数据集字典
        kernel_type: 核函数类型 ('matern' 或 'rbf')
        batch_limit: 批处理限制
    """

    total_samples = sum(len(v) for v in dataset.values())
    processed = 0

    t0 = time.time()
    denoised_dataset: Dict[Tuple[str, int], np.ndarray] = {}

    print(f'开始per-sample模式GPR去噪（分组仅按 SNR 和序列长度 n, 核类型={kernel_type}），总样本数: {total_samples}')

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

    # 仅按 (snr, n) 分组
    snr_groups = group_by_snr_and_length_adaptive(dataset, data_format_2016)

    for (snr_db, n), entries in sorted(snr_groups.items(), key=lambda x: x[0]):
        # 汇总该 SNR+n 组的样本（跨所有调制）
        counts = [len(s) for _, s in entries]
        total_in_group = int(sum(counts))
        if total_in_group == 0 or n == 0:
            # 直接回填空
            for key, samples in entries:
                denoised_dataset[key] = samples
            continue

        # 拼接为统一格式 (M, 2, n) 或 (M, n, 2)
        stacked = np.concatenate([s for _, s in entries], axis=0)
        ls = length_scale_from_snr(float(snr_db))

        # 根据核类型选择核函数
        if kernel_type.lower() == 'matern':
            K = matern_kernel_same_grid(n, ls, nu=0.5)  # 使用ν=1/2
        elif kernel_type.lower() == 'rbf':
            K = rbf_kernel_same_grid(n, ls)
        elif kernel_type.lower() == 'composite':
            # K = composite_kernel_same_grid(n, ls, weights=[0.5, 0.5])  # 等权重组合
            K = composite_kernel_same_grid(n, ls, weights=[0.8, 0.2])  # 等权重组合
        else:
            raise ValueError(f"不支持的核类型: {kernel_type}, 请选择 'matern', 'rbf' 或 'composite'")

        print(f'- 处理 SNR={snr_db}dB, n={n}, 合计样本: {total_in_group}, 模块组合数: {len(entries)} [核类型: {kernel_type}]')

        # per-sample：谱分解一次，样本级噪声方差 σ_i^2 用谱域缩放
        eigvals, eigvecs = np.linalg.eigh(K)  # SPD
        # 每个样本噪声
        M = total_in_group
        sigmas = np.empty((M,), dtype=np.float64)

        # 根据数据格式计算功率
        for i in range(M):
            if data_format_2016:
                # (samples, 2, seq_len)
                i_comp = stacked[i, 0, :]
                q_comp = stacked[i, 1, :]
            else:
                # (samples, seq_len, 2)
                i_comp = stacked[i, :, 0]
                q_comp = stacked[i, :, 1]

            pwr = float(np.mean(i_comp ** 2 + q_comp ** 2))
            sigmas[i] = estimate_noise_std(pwr, float(snr_db))
        noise_vars_samples = sigmas ** 2  # (M,)

        # 构造 Y 与每列噪声方差（实部/虚部共用同一 σ²）
        Y = np.empty((n, M * 2), dtype=np.float64)

        if data_format_2016:
            # (M, 2, n) -> Y[:, even] = I, Y[:, odd] = Q
            Y[:, 0::2] = stacked[:, 0, :].T
            Y[:, 1::2] = stacked[:, 1, :].T
        else:
            # (M, n, 2) -> Y[:, even] = I, Y[:, odd] = Q
            Y[:, 0::2] = stacked[:, :, 0].T
            Y[:, 1::2] = stacked[:, :, 1].T

        noise_vars_cols = np.empty((M * 2,), dtype=np.float64)
        noise_vars_cols[0::2] = noise_vars_samples
        noise_vars_cols[1::2] = noise_vars_samples

        denoised_cols = spectral_gp_denoise_same_inputs(eigvecs, eigvals, Y, noise_vars_cols)

        denoised_group = np.empty_like(stacked)

        if data_format_2016:
            # 转换回 (M, 2, n) 格式
            denoised_group[:, 0, :] = denoised_cols[:, 0::2].T
            denoised_group[:, 1, :] = denoised_cols[:, 1::2].T
        else:
            # 转换回 (M, n, 2) 格式
            denoised_group[:, :, 0] = denoised_cols[:, 0::2].T
            denoised_group[:, :, 1] = denoised_cols[:, 1::2].T

        # 将组结果拆回各 (mod, snr) 键，保持每键内相对顺序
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
    print(f'per-sample模式GPR去噪完成，总用时: {total_time:.2f} 秒')
    return denoised_dataset, total_time


# def apply_efficient_gpr_denoising_per_sample(X_all, y_all, snr_values_all, mods=None, kernel_type='matern'):
def apply_efficient_gpr_denoising_per_sample(X_all, y_all, snr_values_all, mods=None, kernel_type='rbf'):
    """
    Apply efficient GPR denoising using per-sample mode.
    This function reorganizes data by (modulation, SNR) and calls the per-sample GPR implementation.

    Args:
        X_all: Input data array
        y_all: Labels (integer indices)
        snr_values_all: SNR values for each sample
        mods: List of modulation names (if None, will create generic names)
        kernel_type: 核函数类型 ('matern' 或 'rbf')
    """
    # Get modulation types from y_all (assuming integer labels)
    unique_mod_indices = np.unique(y_all)

    # Use provided modulation names or create mock names
    if mods is not None and len(mods) > max(unique_mod_indices):
        mod_names = mods
    else:
        mod_names = [f"MOD{i:02d}" for i in range(max(unique_mod_indices) + 1)]

    # Reorganize data into the format expected by efficient GPR
    # dataset[key] where key is (mod_name, snr_value)
    dataset = {}

    for mod_idx in unique_mod_indices:
        mod_name = mod_names[mod_idx]
        mod_mask = (y_all == mod_idx)

        for snr_val in np.unique(snr_values_all[mod_mask]):
            combined_mask = mod_mask & (snr_values_all == snr_val)
            if np.sum(combined_mask) > 0:
                key = (mod_name, int(snr_val))
                dataset[key] = X_all[combined_mask]

    print(f"Reorganized data into {len(dataset)} (modulation, SNR) groups for per-sample GPR processing...")

    # Apply per-sample GPR denoising
    denoised_dataset, processing_time = apply_gpr_denoising_efficient_per_sample(
        dataset,
        kernel_type=kernel_type,
        batch_limit=4096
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

    print(f"Efficient GPR denoising (per-sample mode) completed in {processing_time:.2f} seconds")
    return denoised_X_all


def apply_efficient_gpr_denoising_per_sample_custom(X_all, y_all, snr_values_all, mods=None,
                                                     kernel_type='rbf', length_scale=None, nu=None):
    """
    Apply efficient GPR denoising with custom parameters.

    Args:
        X_all: Input data array
        y_all: Labels (integer indices)
        snr_values_all: SNR values for each sample
        mods: List of modulation names (if None, will create generic names)
        kernel_type: Kernel type ('rbf', 'matern', or 'composite')
        length_scale: Custom length scale (if None, will use SNR-based adaptive)
        nu: Matern kernel parameter (0.5, 1.5, or 2.5) - only used when kernel_type='matern'
    """
    # Get modulation types from y_all
    unique_mod_indices = np.unique(y_all)

    # Use provided modulation names or create mock names
    if mods is not None and len(mods) > max(unique_mod_indices):
        mod_names = mods
    else:
        mod_names = [f"MOD{i:02d}" for i in range(max(unique_mod_indices) + 1)]

    # Reorganize data into dataset format
    dataset = {}
    for mod_idx in unique_mod_indices:
        mod_name = mod_names[mod_idx]
        mod_mask = (y_all == mod_idx)

        for snr_val in np.unique(snr_values_all[mod_mask]):
            combined_mask = mod_mask & (snr_values_all == snr_val)
            if np.sum(combined_mask) > 0:
                key = (mod_name, int(snr_val))
                dataset[key] = X_all[combined_mask]

    # Custom GPR denoising with specified parameters
    denoised_dataset: Dict[Tuple[str, int], np.ndarray] = {}

    # Detect data format
    first_key = next(iter(dataset.keys()))
    first_samples = dataset[first_key]
    if len(first_samples.shape) == 3:
        if first_samples.shape[1] == 2:
            data_format_2016 = True
        elif first_samples.shape[2] == 2:
            data_format_2016 = False
        else:
            raise ValueError(f"Unrecognized data format: {first_samples.shape}")
    else:
        raise ValueError(f"Expected 3D data, got: {first_samples.shape}")

    # Group by (snr, n)
    snr_groups = group_by_snr_and_length_adaptive(dataset, data_format_2016)

    for (snr_db, n), entries in sorted(snr_groups.items(), key=lambda x: x[0]):
        counts = [len(s) for _, s in entries]
        total_in_group = int(sum(counts))
        if total_in_group == 0 or n == 0:
            for key, samples in entries:
                denoised_dataset[key] = samples
            continue

        # Concatenate samples
        stacked = np.concatenate([s for _, s in entries], axis=0)

        # Use custom length_scale if provided, otherwise use SNR-based
        ls = length_scale if length_scale is not None else length_scale_from_snr(float(snr_db))

        # Select kernel function
        if kernel_type.lower() == 'matern':
            kernel_nu = nu if nu is not None else 0.5
            K = matern_kernel_same_grid(n, ls, nu=kernel_nu)
        elif kernel_type.lower() == 'rbf':
            K = rbf_kernel_same_grid(n, ls)
        elif kernel_type.lower() == 'composite':
            K = composite_kernel_same_grid(n, ls, weights=[0.5, 0.5])
        else:
            raise ValueError(f"Unsupported kernel type: {kernel_type}")

        # Spectral decomposition
        eigvals, eigvecs = np.linalg.eigh(K)

        # Calculate noise variance for each sample
        M = total_in_group
        sigmas = np.empty((M,), dtype=np.float64)

        for i in range(M):
            if data_format_2016:
                i_comp = stacked[i, 0, :]
                q_comp = stacked[i, 1, :]
            else:
                i_comp = stacked[i, :, 0]
                q_comp = stacked[i, :, 1]

            pwr = float(np.mean(i_comp ** 2 + q_comp ** 2))
            sigmas[i] = estimate_noise_std(pwr, float(snr_db))

        noise_vars_samples = sigmas ** 2

        # Construct Y matrix
        Y = np.empty((n, M * 2), dtype=np.float64)
        if data_format_2016:
            Y[:, 0::2] = stacked[:, 0, :].T
            Y[:, 1::2] = stacked[:, 1, :].T
        else:
            Y[:, 0::2] = stacked[:, :, 0].T
            Y[:, 1::2] = stacked[:, :, 1].T

        noise_vars_cols = np.empty((M * 2,), dtype=np.float64)
        noise_vars_cols[0::2] = noise_vars_samples
        noise_vars_cols[1::2] = noise_vars_samples

        # Apply spectral denoising
        denoised_cols = spectral_gp_denoise_same_inputs(eigvecs, eigvals, Y, noise_vars_cols)

        # Reconstruct denoised data
        denoised_group = np.empty_like(stacked)
        if data_format_2016:
            denoised_group[:, 0, :] = denoised_cols[:, 0::2].T
            denoised_group[:, 1, :] = denoised_cols[:, 1::2].T
        else:
            denoised_group[:, :, 0] = denoised_cols[:, 0::2].T
            denoised_group[:, :, 1] = denoised_cols[:, 1::2].T

        # Split back to original keys
        offset = 0
        for key, samples in entries:
            cnt = len(samples)
            denoised_dataset[key] = denoised_group[offset:offset + cnt]
            offset += cnt

    # Reorganize back to original format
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

    return denoised_X_all
