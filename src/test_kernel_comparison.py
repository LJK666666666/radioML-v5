#!/usr/bin/env python3
"""
比较RBF核和马特恩核在滑动窗口GPR去噪中的性能
"""

import numpy as np
import sys
import os

# 添加src路径
sys.path.append('/home/lijunkai/radioML-v4/src')
from efficient_gpr_sliding_window import apply_sliding_window_gpr_denoising_per_sample

def compare_kernels(X_sample, y_sample, snr_sample, mods, window_size=16):
    """比较RBF核和马特恩核的去噪效果"""

    print(f"比较RBF核 vs 马特恩核（窗口大小={window_size}）")
    print(f"测试数据: {X_sample.shape}")

    # 马特恩核版本
    print("\n--- 马特恩核(ν=3/2) ---")
    import time
    start_time = time.time()
    X_matern = apply_sliding_window_gpr_denoising_per_sample(
        X_sample, y_sample, snr_sample, mods,
        window_size=window_size, overlap=8, kernel_type='matern'
    )
    matern_time = time.time() - start_time

    # RBF核版本
    print("\n--- RBF核 ---")
    start_time = time.time()
    X_rbf = apply_sliding_window_gpr_denoising_per_sample(
        X_sample, y_sample, snr_sample, mods,
        window_size=window_size, overlap=8, kernel_type='rbf'
    )
    rbf_time = time.time() - start_time

    # 计算差异
    diff = X_matern - X_rbf
    mse_diff = np.mean(diff ** 2)
    max_diff = np.max(np.abs(diff))

    # 计算去噪效果（相对于原始信号的改善）
    original_power = np.mean(X_sample ** 2)
    matern_power = np.mean(X_matern ** 2)
    rbf_power = np.mean(X_rbf ** 2)

    print(f"\n=== 核函数比较结果 ===")
    print(f"马特恩核用时: {matern_time:.3f}秒")
    print(f"RBF核用时:    {rbf_time:.3f}秒")
    print(f"时间比率:     {matern_time/rbf_time:.2f}")
    print(f"两种核MSE差异: {mse_diff:.2e}")
    print(f"最大绝对差异: {max_diff:.2e}")
    print(f"原始信号功率: {original_power:.3f}")
    print(f"马特恩去噪功率: {matern_power:.3f}")
    print(f"RBF去噪功率:   {rbf_power:.3f}")

    return {
        'matern_time': matern_time,
        'rbf_time': rbf_time,
        'mse_diff': mse_diff,
        'max_diff': max_diff,
        'matern_denoised': X_matern,
        'rbf_denoised': X_rbf
    }

if __name__ == "__main__":
    # 创建测试数据
    np.random.seed(42)
    n_samples = 100
    seq_len = 128
    n_mods = 3

    # 模拟数据: (samples, 2, seq_len)
    X_test = np.random.randn(n_samples, 2, seq_len).astype(np.float32)
    y_test = np.random.randint(0, n_mods, n_samples)
    snr_test = np.random.choice([0, 5, 10], n_samples)
    mods_test = ['BPSK', 'QPSK', '8PSK']

    # 核函数比较
    results = compare_kernels(X_test, y_test, snr_test, mods_test, window_size=16)

    print("\\n测试完成！")
    if results['mse_diff'] < 1e-3:
        print("✅ 两种核函数结果相近")
    else:
        print(f"ℹ️  两种核函数有差异，可能马特恩核提供了不同的平滑特性")