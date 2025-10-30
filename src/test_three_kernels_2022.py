#!/usr/bin/env python3
"""
比较三种核函数在efficient_gpr_per_sample_2022.py中的性能：
- RBF核
- 马特恩核(ν=1/2)
- 复合核(RBF + 马特恩核ν=1/2)
"""

import numpy as np
import sys
import os
import time

# 添加路径
sys.path.append('/home/lijunkai/radioML-v4/src')

def test_three_kernels_comparison():
    """测试三种核函数的性能"""

    print("=== 三种核函数比较测试 ===")

    # 创建测试数据
    np.random.seed(42)
    n_samples = 300
    seq_len = 128
    n_mods = 3

    # 模拟数据: (samples, 2, seq_len)
    X_test = np.random.randn(n_samples, 2, seq_len).astype(np.float32)
    y_test = np.random.randint(0, n_mods, n_samples)
    snr_test = np.random.choice([0, 5, 10], n_samples)
    mods_test = ['BPSK', 'QPSK', '8PSK']

    print(f"测试数据: X={X_test.shape}, y={y_test.shape}, SNR={snr_test.shape}")

    from efficient_gpr_per_sample_2022 import apply_efficient_gpr_denoising_per_sample

    results = {}

    # 测试RBF核
    print("\n--- RBF核测试 ---")
    start_time = time.time()
    X_rbf = apply_efficient_gpr_denoising_per_sample(
        X_test, y_test, snr_test, mods_test, kernel_type='rbf'
    )
    rbf_time = time.time() - start_time
    results['rbf'] = {'time': rbf_time, 'denoised': X_rbf}

    # 测试马特恩核(ν=1/2)
    print("\n--- 马特恩核(ν=1/2)测试 ---")
    start_time = time.time()
    X_matern = apply_efficient_gpr_denoising_per_sample(
        X_test, y_test, snr_test, mods_test, kernel_type='matern'
    )
    matern_time = time.time() - start_time
    results['matern'] = {'time': matern_time, 'denoised': X_matern}

    # 测试复合核
    print("\n--- 复合核(RBF + 马特恩ν=1/2)测试 ---")
    start_time = time.time()
    X_composite = apply_efficient_gpr_denoising_per_sample(
        X_test, y_test, snr_test, mods_test, kernel_type='composite'
    )
    composite_time = time.time() - start_time
    results['composite'] = {'time': composite_time, 'denoised': X_composite}

    # 性能比较
    print(f"\n=== 性能比较结果 ===")
    print(f"RBF核用时:     {rbf_time:.3f}秒")
    print(f"马特恩核用时:   {matern_time:.3f}秒")
    print(f"复合核用时:    {composite_time:.3f}秒")

    # 质量比较（以RBF为基准）
    matern_vs_rbf = X_matern - X_rbf
    composite_vs_rbf = X_composite - X_rbf
    composite_vs_matern = X_composite - X_matern

    print(f"\n=== 质量差异分析 ===")
    print(f"马特恩 vs RBF MSE:      {np.mean(matern_vs_rbf**2):.2e}")
    print(f"复合核 vs RBF MSE:      {np.mean(composite_vs_rbf**2):.2e}")
    print(f"复合核 vs 马特恩 MSE:   {np.mean(composite_vs_matern**2):.2e}")

    # 信号功率保留分析
    original_power = np.mean(X_test ** 2)
    rbf_power = np.mean(X_rbf ** 2)
    matern_power = np.mean(X_matern ** 2)
    composite_power = np.mean(X_composite ** 2)

    print(f"\n=== 信号功率保留分析 ===")
    print(f"原始信号功率:    {original_power:.3f}")
    print(f"RBF功率保留:     {rbf_power:.3f} ({rbf_power/original_power:.1%})")
    print(f"马特恩功率保留:   {matern_power:.3f} ({matern_power/original_power:.1%})")
    print(f"复合核功率保留:   {composite_power:.3f} ({composite_power/original_power:.1%})")

    # SNR分层分析
    print(f"\n=== SNR分层功率保留分析 ===")
    for snr in [0, 5, 10]:
        snr_mask = (snr_test == snr)
        if np.sum(snr_mask) > 0:
            orig_snr_power = np.mean(X_test[snr_mask] ** 2)
            rbf_snr_power = np.mean(X_rbf[snr_mask] ** 2)
            matern_snr_power = np.mean(X_matern[snr_mask] ** 2)
            composite_snr_power = np.mean(X_composite[snr_mask] ** 2)

            print(f"SNR {snr}dB:")
            print(f"  RBF保留率:     {rbf_snr_power/orig_snr_power:.1%}")
            print(f"  马特恩保留率:   {matern_snr_power/orig_snr_power:.1%}")
            print(f"  复合核保留率:   {composite_snr_power/orig_snr_power:.1%}")

    # 推荐
    print(f"\n=== 推荐结果 ===")

    # 找出功率保留最好的
    power_ratios = {
        'RBF': rbf_power/original_power,
        'Matern': matern_power/original_power,
        'Composite': composite_power/original_power
    }

    best_power = max(power_ratios, key=power_ratios.get)
    print(f"最佳功率保留: {best_power} ({power_ratios[best_power]:.1%})")

    # 找出速度最快的
    times = {'RBF': rbf_time, 'Matern': matern_time, 'Composite': composite_time}
    fastest = min(times, key=times.get)
    print(f"最快处理速度: {fastest} ({times[fastest]:.3f}秒)")

    return results

if __name__ == "__main__":
    test_three_kernels_comparison()