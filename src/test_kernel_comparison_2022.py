#!/usr/bin/env python3
"""
比较 efficient_gpr_per_sample_2022.py 中 RBF核 vs 马特恩核 的性能
"""

import numpy as np
import sys
import os
import time

# 添加路径
sys.path.append('/home/lijunkai/radioML-v4/src')

def test_kernel_comparison_2022():
    """测试2022版本中不同核函数的性能"""

    print("=== 2022版本核函数比较测试 ===")

    # 创建测试数据
    np.random.seed(42)
    n_samples = 200
    seq_len = 128
    n_mods = 3

    # 模拟数据: (samples, 2, seq_len)
    X_test = np.random.randn(n_samples, 2, seq_len).astype(np.float32)
    y_test = np.random.randint(0, n_mods, n_samples)
    snr_test = np.random.choice([0, 5, 10], n_samples)
    mods_test = ['BPSK', 'QPSK', '8PSK']

    print(f"测试数据: X={X_test.shape}, y={y_test.shape}, SNR={snr_test.shape}")

    # 测试RBF核
    print("\n--- RBF核测试 ---")
    from efficient_gpr_per_sample_2022 import apply_efficient_gpr_denoising_per_sample

    start_time = time.time()
    X_rbf = apply_efficient_gpr_denoising_per_sample(
        X_test, y_test, snr_test, mods_test, kernel_type='rbf'
    )
    rbf_time = time.time() - start_time

    # 测试马特恩核
    print("\n--- 马特恩核(ν=3/2)测试 ---")
    start_time = time.time()
    X_matern = apply_efficient_gpr_denoising_per_sample(
        X_test, y_test, snr_test, mods_test, kernel_type='matern'
    )
    matern_time = time.time() - start_time

    # 性能比较
    print(f"\n=== 性能比较结果 ===")
    print(f"RBF核用时:     {rbf_time:.3f}秒")
    print(f"马特恩核用时:   {matern_time:.3f}秒")
    print(f"时间比率:      {matern_time/rbf_time:.2f}")

    # 质量比较
    diff = X_matern - X_rbf
    mse_diff = np.mean(diff ** 2)
    max_diff = np.max(np.abs(diff))

    print(f"MSE差异:       {mse_diff:.2e}")
    print(f"最大绝对差异:  {max_diff:.2e}")

    # 信号功率比较
    original_power = np.mean(X_test ** 2)
    rbf_power = np.mean(X_rbf ** 2)
    matern_power = np.mean(X_matern ** 2)

    print(f"\n=== 信号功率比较 ===")
    print(f"原始信号功率:  {original_power:.3f}")
    print(f"RBF去噪功率:   {rbf_power:.3f} (保留率: {rbf_power/original_power:.1%})")
    print(f"马特恩去噪功率: {matern_power:.3f} (保留率: {matern_power/original_power:.1%})")

    # 按SNR分析
    print(f"\n=== 按SNR分析 ===")
    for snr in [0, 5, 10]:
        snr_mask = (snr_test == snr)
        if np.sum(snr_mask) > 0:
            rbf_snr_power = np.mean(X_rbf[snr_mask] ** 2)
            matern_snr_power = np.mean(X_matern[snr_mask] ** 2)
            orig_snr_power = np.mean(X_test[snr_mask] ** 2)

            print(f"SNR {snr}dB:")
            print(f"  RBF功率保留率:    {rbf_snr_power/orig_snr_power:.1%}")
            print(f"  马特恩功率保留率:  {matern_snr_power/orig_snr_power:.1%}")

if __name__ == "__main__":
    test_kernel_comparison_2022()