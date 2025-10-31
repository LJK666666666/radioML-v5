#!/usr/bin/env python3
"""
RadioML RML22.01A Signal Classification

Usage examples:
python main_2022.py --models resnet cnn1d --mode train
python main_2022.py --models hybrid_complex_resnet --mode evaluate
python main_2022.py --models amcnet --mode all --epochs 100
"""

import os
import argparse
import time
import random
import numpy as np
import tensorflow as tf
import json
import csv
from datetime import datetime

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('ERROR')

# Import project modules
from preprocess_2022 import prepare_data_by_snr_stratified_2022
from train import train_model, plot_training_history, train_model_resume
from models import (
    build_cnn1d_model, build_cnn2d_model, build_resnet_model, build_complex_nn_model,
    get_callbacks,
    build_hybrid_complex_resnet_model, build_lightweight_hybrid_model,
    # AMC-Net model
    build_amcnet_model,
    # ULCNN models
    build_mcldnn_model, build_scnn_model, build_mcnet_model, build_pet_model, build_ulcnn_model,
    # G-PET models (PET with learnable GPR denoising)
    build_gpet_model, build_gpet_lightweight_model,
    # New ultra-lightweight hybrid models
    build_ultra_lightweight_hybrid_model, build_micro_lightweight_hybrid_model
)
from evaluate import evaluate_by_snr

# Import custom layers for model loading
from model.complex_nn_model import (
    ComplexConv1D, ComplexBatchNormalization, ComplexDense, ComplexMagnitude,
    ComplexActivation, ComplexPooling1D,
    complex_relu, mod_relu, zrelu, crelu, cardioid, complex_tanh, phase_amplitude_activation,
    complex_elu, complex_leaky_relu, complex_swish, real_imag_mixed_relu
)
from model.hybrid_complex_resnet_model import (
    ComplexResidualBlock, ComplexResidualBlockAdvanced, ComplexGlobalAveragePooling1D
)

# Import ULCNN complex layers for model loading
try:
    from model.complexnn import (
        ComplexConv1D as ULCNNComplexConv1D,
        ComplexBatchNormalization as ULCNNComplexBatchNormalization,
        ComplexDense as ULCNNComplexDense,
        ChannelShuffle, DWConvMobile, ChannelAttention
    )
    ULCNN_LAYERS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: ULCNN complex layers not available: {e}")
    ULCNN_LAYERS_AVAILABLE = False


def set_random_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)
    print(f"Random seed set to {seed}")


def configure_gpu(gpu_id=None):
    """Configure GPU devices for training"""
    gpus = tf.config.list_physical_devices('GPU')

    if not gpus:
        print("No GPUs found. Using CPU for training.")
        return

    print(f"Available GPUs: {[gpu.name for gpu in gpus]}")

    if gpu_id is None:
        print("Using all available GPUs")
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(f"GPU configuration error: {e}")
    else:
        try:
            gpu_ids = [int(x.strip()) for x in gpu_id.split(',')]
            selected_gpus = [gpus[i] for i in gpu_ids if i < len(gpus)]

            if not selected_gpus:
                print(f"Invalid GPU ID(s): {gpu_id}. Using all available GPUs.")
                selected_gpus = gpus

            tf.config.set_visible_devices(selected_gpus, 'GPU')
            print(f"Using GPU(s): {[gpu.name for gpu in selected_gpus]}")

            for gpu in selected_gpus:
                tf.config.experimental.set_memory_growth(gpu, True)

        except (ValueError, IndexError) as e:
            print(f"Error parsing GPU ID '{gpu_id}': {e}")
            print("Using all available GPUs")
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(f"GPU configuration error: {e}")


def load_radioml_2022_data(dataset_path):
    """Load RML22.01A dataset"""
    try:
        import pickle
        with open(dataset_path, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
        print("Dataset loaded successfully!")
        return data
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None


def explore_dataset_2022(dataset_path, sample_size=10000):
    """Explore RML22.01A dataset structure"""
    data = load_radioml_2022_data(dataset_path)
    if data is None:
        return None, None

    # Extract modulation types and SNRs from keys
    mods = list(set([key[0] for key in data.keys()]))
    snrs = list(set([key[1] for key in data.keys()]))
    mods.sort()
    snrs.sort()

    print(f"RML22.01A Dataset Overview:")
    print(f"Total (modulation, SNR) combinations: {len(data.keys())}")
    print(f"Modulation types ({len(mods)}): {mods}")
    print(f"SNR range: {min(snrs)} to {max(snrs)} dB")
    print(f"SNR values: {snrs}")

    # Check sample shapes
    sample_key = list(data.keys())[0]
    sample_data = data[sample_key]
    print(f"Sample shape for {sample_key}: {sample_data.shape}")
    print(f"Data type: {sample_data.dtype}")

    # Calculate total samples
    total_samples = sum(len(data[key]) for key in data.keys())
    print(f"Total samples in dataset: {total_samples:,}")

    return mods, snrs


def plot_signal_examples_2022(dataset_path, mods, snrs, output_dir):
    """Plot signal examples for RML22.01A dataset"""
    data = load_radioml_2022_data(dataset_path)
    if data is None:
        return

    os.makedirs(output_dir, exist_ok=True)

    import matplotlib.pyplot as plt

    # Plot modulation examples at highest SNR
    highest_snr = max(snrs)
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()

    for i, mod in enumerate(mods):
        if i >= len(axes):
            break

        if (mod, highest_snr) in data:
            signal_data = data[(mod, highest_snr)][0]  # First sample
            i_signal = signal_data[0, :]  # I component
            q_signal = signal_data[1, :]  # Q component

            axes[i].plot(i_signal, label='I', alpha=0.8)
            axes[i].plot(q_signal, label='Q', alpha=0.8)
            axes[i].set_title(f'{mod} (SNR={highest_snr}dB)')
            axes[i].set_xlabel('Sample')
            axes[i].set_ylabel('Amplitude')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)

    # Hide unused subplots
    for i in range(len(mods), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'modulation_examples_2022_{time.strftime("%Y%m%d_%H%M%S")}.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

    # Plot constellation examples
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()

    for i, mod in enumerate(mods):
        if i >= len(axes):
            break

        if (mod, highest_snr) in data:
            signal_data = data[(mod, highest_snr)][:100]  # First 100 samples
            i_data = signal_data[:, 0, :].flatten()
            q_data = signal_data[:, 1, :].flatten()

            axes[i].scatter(i_data, q_data, alpha=0.3, s=1)
            axes[i].set_title(f'{mod} Constellation (SNR={highest_snr}dB)')
            axes[i].set_xlabel('I')
            axes[i].set_ylabel('Q')
            axes[i].grid(True, alpha=0.3)
            axes[i].set_aspect('equal', adjustable='box')

    # Hide unused subplots
    for i in range(len(mods), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'constellations_2022_{time.strftime("%Y%m%d_%H%M%S")}.png'),
                dpi=150, bbox_inches='tight')
    plt.close()


def get_file_suffix_2022(denoising_method, augment_data):
    """Generate suffix for file names based on denoising method and data augmentation for 2022 dataset"""
    suffix = "_2022"  # Always include 2022 identifier
    if denoising_method and denoising_method != 'none':
        suffix += f"_{denoising_method}"
    if augment_data:
        suffix += "_augment"
    return suffix


def get_custom_objects_for_model(model_name):
    """Get custom objects dict for specific model types that need them"""
    # Models that need complex layer custom objects
    complex_models = ['complex_nn', 'hybrid_complex_resnet', 'lightweight_hybrid',
                     'ultra_lightweight_hybrid', 'micro_lightweight_hybrid']

    # ULCNN models that need complex layer custom objects
    ulcnn_complex_models = ['ulcnn', 'mcldnn', 'pet']  # mcnet and scnn use standard layers

    # AMC-Net models that need custom objects
    amcnet_models = ['amcnet']

    # G-PET models that need custom objects
    gpet_models = ['g_pet', 'g_pet_lightweight']

    if model_name in complex_models or model_name in ulcnn_complex_models:
        custom_objects = {
            'ComplexConv1D': ComplexConv1D,
            'ComplexBatchNormalization': ComplexBatchNormalization,
            'ComplexDense': ComplexDense,
            'ComplexMagnitude': ComplexMagnitude,
            'ComplexActivation': ComplexActivation,
            'ComplexPooling1D': ComplexPooling1D,
            'ComplexResidualBlock': ComplexResidualBlock,
            'ComplexResidualBlockAdvanced': ComplexResidualBlockAdvanced,
            'ComplexGlobalAveragePooling1D': ComplexGlobalAveragePooling1D,
            'complex_relu': complex_relu,
            'mod_relu': mod_relu,
            'zrelu': zrelu,
            'crelu': crelu,
            'cardioid': cardioid,
            'complex_tanh': complex_tanh,
            'phase_amplitude_activation': phase_amplitude_activation,
            'complex_elu': complex_elu,
            'complex_leaky_relu': complex_leaky_relu,
            'complex_swish': complex_swish,
            'real_imag_mixed_relu': real_imag_mixed_relu
        }

        if model_name in ulcnn_complex_models:
            from model.pet_model import (
                cos_function, sin_function, transpose_function,
                extract_i_2016, extract_q_2016, extract_i_2018, extract_q_2018,
                legacy_cos_lambda, legacy_sin_lambda, legacy_transpose_lambda,
                legacy_extract_i_lambda, legacy_extract_q_lambda,
            )

            custom_objects.update({
                'cos_function': cos_function,
                'sin_function': sin_function,
                'transpose_function': transpose_function,
                'extract_i_2016': extract_i_2016,
                'extract_q_2016': extract_q_2016,
                'extract_i_2018': extract_i_2018,
                'extract_q_2018': extract_q_2018,
                'legacy_cos_lambda': legacy_cos_lambda,
                'legacy_sin_lambda': legacy_sin_lambda,
                'legacy_transpose_lambda': legacy_transpose_lambda,
                'legacy_extract_i_lambda': legacy_extract_i_lambda,
                'legacy_extract_q_lambda': legacy_extract_q_lambda,
            })

        # Add ULCNN-specific layers if available
        if ULCNN_LAYERS_AVAILABLE:
            from model.complexnn import (
                TransposeLayer, ExtractChannelLayer, TrigonometricLayer, sqrt_init
            )
            custom_objects.update({
                'ULCNNComplexConv1D': ULCNNComplexConv1D,
                'ULCNNComplexBatchNormalization': ULCNNComplexBatchNormalization,
                'ULCNNComplexDense': ULCNNComplexDense,
                'ChannelShuffle': ChannelShuffle,
                'DWConvMobile': DWConvMobile,
                'ChannelAttention': ChannelAttention,
                'TransposeLayer': TransposeLayer,
                'ExtractChannelLayer': ExtractChannelLayer,
                'TrigonometricLayer': TrigonometricLayer,
                'sqrt_init': sqrt_init
            })

        return custom_objects
    elif model_name in amcnet_models:
        # AMC-Net custom objects
        from model.amcnet_model import (
            Conv_Block, MultiScaleModule, TinyMLP, AdaCorrModule, FeaFusionModule,
            L2NormalizeWidthLayer, SqueezeHeightLayer, TransposeChannelWidthLayer, GlobalAvgPoolWidthLayer
        )
        custom_objects = {
            'Conv_Block': Conv_Block,
            'MultiScaleModule': MultiScaleModule,
            'TinyMLP': TinyMLP,
            'AdaCorrModule': AdaCorrModule,
            'FeaFusionModule': FeaFusionModule,
            'L2NormalizeWidthLayer': L2NormalizeWidthLayer,
            'SqueezeHeightLayer': SqueezeHeightLayer,
            'TransposeChannelWidthLayer': TransposeChannelWidthLayer,
            'GlobalAvgPoolWidthLayer': GlobalAvgPoolWidthLayer,
        }
        return custom_objects
    elif model_name in gpet_models:
        # G-PET custom objects
        from model.g_pet_model import (
            SignalNoiseDecompositionUNet, UNetDenoising, TransposeLayer, ExtractChannelLayer,
            TrigonometricLayer, TileLayer, ExpandDimsLayer
        )

        custom_objects = {
            # G-PET specific layers
            'SignalNoiseDecompositionUNet': SignalNoiseDecompositionUNet,
            'UNetDenoising': UNetDenoising,
            'TransposeLayer': TransposeLayer,
            'ExtractChannelLayer': ExtractChannelLayer,
            'TrigonometricLayer': TrigonometricLayer,
            'TileLayer': TileLayer,
            'ExpandDimsLayer': ExpandDimsLayer,
        }
        return custom_objects
    return None


def evaluate_model_variants_2022(model_name, model_base_path, X_test, y_test, snr_test, mods, results_dir, suffix="", custom_objects=None):
    """Evaluate both the best model and the last epoch model for RML22.01A"""

    # 检查是否是双输入模型
    is_dual_input = model_name in ['g_pet', 'g_pet_lightweight']

    # 准备评估数据
    if is_dual_input:
        print("检测到双输入模型，准备SNR数据...")
        snr_input = snr_test.reshape(-1, 1).astype(np.float32)
        eval_data = [X_test, snr_input]
    else:
        eval_data = X_test

    # Standard Keras model evaluation
    best_model_path = model_base_path + ".keras"
    if os.path.exists(best_model_path):
        print(f"\nEvaluating {model_name} Model (Best)...")
        try:
            if custom_objects:
                best_model = tf.keras.models.load_model(best_model_path, custom_objects=custom_objects)
            else:
                best_model = tf.keras.models.load_model(best_model_path)
            print(f"Successfully loaded best model from {best_model_path}")

            if is_dual_input:
                # 双输入模型的评估
                evaluate_dual_input_by_snr(
                    best_model,
                    eval_data, y_test, snr_test, mods,
                    os.path.join(results_dir, f'{model_name}_evaluation_results{suffix}')
                )
            else:
                # 标准单输入模型的评估
                evaluate_by_snr(
                    best_model,
                    X_test, y_test, snr_test, mods,
                    os.path.join(results_dir, f'{model_name}_evaluation_results{suffix}')
                )
        except Exception as e:
            print(f"Error loading or evaluating best model {best_model_path}: {e}")
    else:
        print(f"Best model {best_model_path} not found for evaluation.")

    # Evaluate last epoch model
    last_model_path = model_base_path + "_last.keras"
    if os.path.exists(last_model_path):
        print(f"\nEvaluating {model_name} Model (Last Epoch)...")
        try:
            if custom_objects:
                last_model = tf.keras.models.load_model(last_model_path, custom_objects=custom_objects)
            else:
                last_model = tf.keras.models.load_model(last_model_path)
            print(f"Successfully loaded last epoch model from {last_model_path}")

            if is_dual_input:
                # 双输入模型的评估
                evaluate_dual_input_by_snr(
                    last_model,
                    eval_data, y_test, snr_test, mods,
                    os.path.join(results_dir, f'{model_name}_evaluation_results_last{suffix}')
                )
            else:
                # 标准单输入模型的评估
                evaluate_by_snr(
                    last_model,
                    X_test, y_test, snr_test, mods,
                    os.path.join(results_dir, f'{model_name}_evaluation_results_last{suffix}')
                )
        except Exception as e:
            print(f"Error loading or evaluating last model {last_model_path}: {e}")
    else:
        print(f"Last model {last_model_path} not found for evaluation.")


def evaluate_dual_input_by_snr(model, eval_data, y_test, snr_test, mods, output_dir):
    """
    双输入模型的SNR分层评估

    Args:
        model: 双输入模型
        eval_data: [X_test, snr_input] 评估数据
        y_test: 测试标签
        snr_test: SNR值
        mods: 调制类型列表
        output_dir: 输出目录
    """
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib.pyplot as plt
    import os

    os.makedirs(output_dir, exist_ok=True)

    # 预测
    y_pred = model.predict(eval_data, verbose=1)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)

    # 总体准确率
    overall_accuracy = np.mean(y_pred_classes == y_true_classes)
    print(f"Overall accuracy: {overall_accuracy:.4f}")

    # 保存总体准确率
    with open(os.path.join(output_dir, 'overall_accuracy.txt'), 'w') as f:
        f.write(f"{overall_accuracy:.4f}")

    # 按SNR分层评估
    unique_snrs = sorted(np.unique(snr_test))
    snr_accuracies = []

    for snr in unique_snrs:
        snr_mask = (snr_test == snr)
        if np.sum(snr_mask) > 0:
            snr_accuracy = np.mean(y_pred_classes[snr_mask] == y_true_classes[snr_mask])
            snr_accuracies.append(snr_accuracy)
            print(f"SNR {snr} dB: Accuracy = {snr_accuracy:.4f}")

    # 保存SNR分层结果
    snr_results = []
    for snr, acc in zip(unique_snrs, snr_accuracies):
        snr_results.append({'snr': snr, 'accuracy': acc})

    # 保存分类报告
    report = classification_report(y_true_classes, y_pred_classes, target_names=mods)
    print(f"\nClassification Report:\n{report}")

    with open(os.path.join(output_dir, 'classification_report.txt'), 'w') as f:
        f.write(report)

    # 保存评估摘要
    with open(os.path.join(output_dir, 'evaluation_summary.txt'), 'w') as f:
        f.write(f"Overall accuracy: {overall_accuracy:.4f}\n\n")
        f.write("SNR-wise accuracy:\n")
        for snr, acc in zip(unique_snrs, snr_accuracies):
            f.write(f"SNR {snr} dB: {acc:.4f}\n")
        f.write(f"\nClassification Report:\n{report}")

    print(f"Evaluation summary saved to {output_dir}/evaluation_summary.txt")


def convert_data_format_for_model(X, model_name):
    """Convert data format for specific model requirements"""
    if model_name in ['complex_nn', 'hybrid_complex_resnet', 'lightweight_hybrid',
                     'ultra_lightweight_hybrid', 'micro_lightweight_hybrid']:
        # These models expect complex format
        return X.astype(np.complex64)
    else:
        # Standard models expect float32
        return X.astype(np.float32)


def train_selected_models_2022(selected_models, X_train, y_train, X_val, y_val, input_shape, num_classes,
                         models_dir, plots_dir, suffix, batch_size, epochs, snr_train=None, snr_val=None):
    """Train all selected models for 2022 dataset"""

    for model_name in selected_models:
        print(f"\n{'='*60}")
        print(f"Training {model_name.upper()} Model on RML22.01A...")
        print(f"{'='*60}")

        try:
            # Convert data format for model compatibility
            X_train_model = convert_data_format_for_model(X_train, model_name)
            X_val_model = convert_data_format_for_model(X_val, model_name)

            # Handle special data preparation for CNN2D
            if model_name == 'cnn2d':
                # Reshape data for 2D model - add channel dimension
                X_train_model = X_train_model.reshape(X_train_model.shape[0], X_train_model.shape[1], X_train_model.shape[2], 1)
                X_val_model = X_val_model.reshape(X_val_model.shape[0], X_val_model.shape[1], X_val_model.shape[2], 1)
                # Update input shape for CNN2D
                model_input_shape = (X_train_model.shape[1], X_train_model.shape[2], 1)
            else:
                model_input_shape = X_train_model.shape[1:]

            # Build model
            model = build_model_by_name(model_name, model_input_shape, num_classes)

            print(f"Model architecture for {model_name}:")
            model.summary()

            # 检查是否是双输入模型（如G-PET）
            if model_name in ['g_pet', 'g_pet_lightweight'] and snr_train is not None:
                print("使用双输入模式（信号 + SNR）")
                # 准备SNR输入
                snr_train_input = snr_train.reshape(-1, 1).astype(np.float32)
                snr_val_input = snr_val.reshape(-1, 1).astype(np.float32)

                # 双输入训练
                history = train_model_dual_input(
                    model,
                    [X_train_model, snr_train_input], y_train,
                    [X_val_model, snr_val_input], y_val,
                    os.path.join(models_dir, f"{model_name}_model{suffix}.keras"),
                    batch_size=batch_size,
                    epochs=epochs
                )
            else:
                # 单输入训练（标准模式）
                print("使用单输入模式（仅信号）")
                history = train_model(
                    model,
                    X_train_model, y_train,
                    X_val_model, y_val,
                    os.path.join(models_dir, f"{model_name}_model{suffix}.keras"),
                    batch_size=batch_size,
                    epochs=epochs
                )

            # Plot and save training history
            plot_training_history(
                history,
                os.path.join(plots_dir, f"{model_name}_training_history{suffix}.png")
            )

            print(f"Successfully completed training for {model_name} on RML22.01A")

        except Exception as e:
            print(f"Error training {model_name}: {e}")
            continue


def train_model_dual_input(model, X_train, y_train, X_val, y_val, model_path, batch_size=128, epochs=100):
    """
    双输入模型的训练函数

    Args:
        model: 双输入模型
        X_train: [signal_train, snr_train] 训练数据
        y_train: 训练标签
        X_val: [signal_val, snr_val] 验证数据
        y_val: 验证标签
        model_path: 模型保存路径
        batch_size: 批大小
        epochs: 训练轮数

    Returns:
        训练历史
    """
    # 导入train模块的回调函数
    from models import get_callbacks, get_detailed_logging_callback
    import os

    # 创建保存目录
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    # 准备回调
    callbacks = get_callbacks(model_path)

    # 添加详细日志
    model_name = os.path.splitext(os.path.basename(model_path))[0]
    log_dir = os.path.join(os.path.dirname(model_path), "logs")
    detailed_logger = get_detailed_logging_callback(log_dir, model_name)
    callbacks.append(detailed_logger)

    # 准备last模型路径
    last_model_path = model_path.replace('.keras', '_last.keras')

    # Last模型保存回调
    class LastModelSaver(tf.keras.callbacks.Callback):
        def __init__(self, save_path):
            self.save_path = save_path

        def on_epoch_end(self, epoch, logs=None):
            self.model.save(self.save_path)

    callbacks.append(LastModelSaver(last_model_path))

    print(f"Training dual-input model, saving best to {model_path}")

    # 训练模型
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    return history


def load_training_log(log_file_path):
    """Load existing training log and return the last learning rate and epoch"""
    try:
        if log_file_path.endswith('.json'):
            with open(log_file_path, 'r') as f:
                log_data = json.load(f)

            if 'epochs' in log_data and len(log_data['epochs']) > 0:
                last_epoch = log_data['epochs'][-1]
                return last_epoch.get('learning_rate', 0.001), len(log_data['epochs']), log_data

        elif log_file_path.endswith('.csv'):
            import pandas as pd
            df = pd.read_csv(log_file_path)
            if not df.empty:
                last_row = df.iloc[-1]
                return last_row.get('learning_rate', 0.001), len(df), None

    except Exception as e:
        print(f"Warning: Could not load training log from {log_file_path}: {e}")

    return 0.001, 0, None


def resume_training_selected_models_2022(selected_models, X_train, y_train, X_val, y_val, input_shape, num_classes,
                                        models_dir, plots_dir, suffix, batch_size, epochs):
    """Resume training for selected models from last checkpoint"""

    for model_name in selected_models:
        print(f"\n{'='*60}")
        print(f"Resuming Training for {model_name.upper()} Model on RML22.01A...")
        print(f"{'='*60}")

        try:
            # Define file paths
            model_path = os.path.join(models_dir, f"{model_name}_model{suffix}_last.keras")
            best_model_path = os.path.join(models_dir, f"{model_name}_model{suffix}.keras")
            log_json_path = os.path.join(models_dir, "logs", f"{model_name}_model{suffix}_detailed_log.json")
            log_csv_path = os.path.join(models_dir, "logs", f"{model_name}_model{suffix}_detailed_log.csv")

            # Check if last model exists
            if not os.path.exists(model_path):
                print(f"No last checkpoint found for {model_name} at {model_path}")
                print(f"Please train the model first using --mode train")
                continue

            print(f"Loading model from checkpoint: {model_path}")

            # Convert data format for model compatibility
            X_train_model = convert_data_format_for_model(X_train, model_name)
            X_val_model = convert_data_format_for_model(X_val, model_name)

            # Handle special data preparation for CNN2D
            if model_name == 'cnn2d':
                X_train_model = X_train_model.reshape(X_train_model.shape[0], X_train_model.shape[1], X_train_model.shape[2], 1)
                X_val_model = X_val_model.reshape(X_val_model.shape[0], X_val_model.shape[1], X_val_model.shape[2], 1)

            # Load the model
            custom_objects = get_custom_objects_for_model(model_name)
            model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)

            # Load training log to get last learning rate and epoch
            initial_lr, start_epoch, existing_log_data = load_training_log(log_json_path)
            print(f"Resuming from epoch {start_epoch + 1} with learning rate {initial_lr}")

            # Update model's learning rate
            model.optimizer.learning_rate.assign(initial_lr)

            print(f"Model architecture for {model_name}:")
            model.summary()

            # Resume training
            history = train_model_resume(
                model,
                X_train_model, y_train,
                X_val_model, y_val,
                best_model_path,
                model_path,
                batch_size=batch_size,
                epochs=epochs,
                initial_epoch=start_epoch,
                log_json_path=log_json_path,
                log_csv_path=log_csv_path,
                existing_log_data=existing_log_data
            )

            # Plot and save training history (will append to existing plot)
            plot_training_history(
                history,
                os.path.join(plots_dir, f"{model_name}_training_history{suffix}.png")
            )

            print(f"Successfully resumed and completed training for {model_name} on RML22.01A")

        except Exception as e:
            print(f"Error resuming training for {model_name}: {e}")
            continue


def evaluate_selected_models_2022(selected_models, X_test, y_test, snr_test, mods,
                           models_dir, results_dir, suffix):
    """Evaluate all selected models for RML22.01A"""

    # Enable unsafe deserialization for models with custom layers
    tf.keras.config.enable_unsafe_deserialization()

    for model_name in selected_models:
        print(f"\n{'='*60}")
        print(f"Evaluating {model_name.upper()} Model...")
        print(f"{'='*60}")

        try:
            # Get custom objects if needed
            custom_objects = get_custom_objects_for_model(model_name)

            # Get model base path
            model_base_path = os.path.join(models_dir, f"{model_name}_model{suffix}")

            # Evaluate model variants (best and last)
            evaluate_model_variants_2022(
                model_name, model_base_path, X_test, y_test, snr_test, mods,
                results_dir, suffix, custom_objects
            )

            print(f"Successfully completed evaluation for {model_name}")

        except Exception as e:
            print(f"Error evaluating {model_name}: {e}")
            continue


def get_available_models():
    """Return list of all available model types"""
    return [
        'cnn1d', 'cnn2d', 'resnet', 'complex_nn',
        'hybrid_complex_resnet', 'lightweight_hybrid',
        # AMC-Net model
        'amcnet',
        # ULCNN models
        'mcldnn', 'scnn', 'mcnet', 'pet', 'ulcnn',
        # G-PET models (PET with learnable GPR denoising)
        'g_pet', 'g_pet_lightweight',
        # New ultra-lightweight hybrid models
        'ultra_lightweight_hybrid', 'micro_lightweight_hybrid'
    ]


def expand_model_selection(selected_models):
    """Expand model selection to handle special cases"""
    expanded_models = []
    for model in selected_models:
        expanded_models.append(model)
    return expanded_models


def build_model_by_name(model_name, input_shape, num_classes):
    """Build a model by name and return the model instance"""
    model_builders = {
        'cnn1d': build_cnn1d_model,
        'cnn2d': build_cnn2d_model,
        'resnet': build_resnet_model,
        'complex_nn': build_complex_nn_model,
        'hybrid_complex_resnet': build_hybrid_complex_resnet_model,
        'lightweight_hybrid': build_lightweight_hybrid_model,
        # AMC-Net model
        'amcnet': build_amcnet_model,
        # ULCNN models
        'mcldnn': build_mcldnn_model,
        'scnn': build_scnn_model,
        'mcnet': build_mcnet_model,
        'pet': build_pet_model,
        'ulcnn': build_ulcnn_model,
        # G-PET models
        'g_pet': build_gpet_model,
        'g_pet_lightweight': build_gpet_lightweight_model,
        # New ultra-lightweight hybrid models
        'ultra_lightweight_hybrid': build_ultra_lightweight_hybrid_model,
        'micro_lightweight_hybrid': build_micro_lightweight_hybrid_model,
    }

    if model_name in model_builders:
        return model_builders[model_name](input_shape, num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def validate_model_selection(selected_models):
    """Validate that all selected models are available"""
    available_models = get_available_models()
    invalid_models = [model for model in selected_models if model not in available_models]

    if invalid_models:
        print(f"Error: Invalid model(s) selected: {invalid_models}")
        print(f"Available models: {available_models}")
        return False

    return True


def main():
    parser = argparse.ArgumentParser(
        description='RadioML RML22.01A Signal Classification with Flexible Model Selection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --models resnet cnn1d --mode train
  %(prog)s --models hybrid_complex_resnet --mode evaluate
  %(prog)s --models amcnet --mode all --epochs 100
  %(prog)s --models resnet --mode train  # Use stratified splitting by (modulation, SNR)
  %(prog)s --models cnn1d resnet --mode train --gpu_id 0  # Use GPU 0 only
  %(prog)s --models resnet --mode train --gpu_id 0,1  # Use GPU 0 and 1
  %(prog)s --models resnet --mode train --max_samples_per_class_snr 1000  # Limit samples for faster training
        """
    )

    parser.add_argument('--mode', type=str, default='all',
                        choices=['explore', 'train', 'evaluate', 'all', 'resume'],
                        help='Mode of operation (resume: resume training from last checkpoint)')

    parser.add_argument('--models', type=str, nargs='+',
                        choices=get_available_models(),
                        required=True,
                        help='Model architectures to use (select multiple)')

    # parser.add_argument('--dataset_path', type=str, default='../data/RML22.01A',
    #                     help='Path to the RML22.01A dataset')
    parser.add_argument('--dataset_path', type=str, default='../data/RML22',
                        help='Path to the RML22.01A dataset')

    parser.add_argument('--output_dir', type=str, default='../output_2022',
                        help='Directory for outputs (specific to 2022 dataset)')

    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')

    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for training')

    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility')

    parser.add_argument('--augment_data', action='store_true',
                        help='Enable data augmentation for training data (11 rotations, 30 deg increments)')

    parser.add_argument('--denoising_method', type=str, default='none',
                        choices=['gpr', 'efficient_gpr_per_sample', 'sliding_window_gpr', 'half_gpr', 'none'],
                        help='Denoising method to apply to the signals')

    parser.add_argument('--denoised_cache_dir', type=str, default='../denoised_datasets',
                        help='Directory to save/load cached denoised datasets')

    parser.add_argument('--gpu_id', type=str, default=None,
                        help='GPU device ID to use for training (e.g., "0", "1", "0,1" for multiple GPUs). If not specified, uses all available GPUs.')

    parser.add_argument('--max_samples_per_class_snr', type=int, default=None,
                        help='Maximum number of samples per (modulation class, SNR) combination. Use this to create smaller datasets for faster training/testing.')

    args = parser.parse_args()

    # Validate model selection
    if not validate_model_selection(args.models):
        return

    # Expand model selection
    selected_models = expand_model_selection(args.models)

    print(f"Selected models for processing on RML22.01A: {selected_models}")
    print(f"Total models selected: {len(selected_models)}")

    # Set random seed
    set_random_seed(args.random_seed)

    # Configure GPU devices
    configure_gpu(args.gpu_id)

    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    models_dir = os.path.join(args.output_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    # Create logs subdirectory
    os.makedirs(os.path.join(models_dir, 'logs'), exist_ok=True)
    results_dir = os.path.join(args.output_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    plots_dir = os.path.join(args.output_dir, 'training_plots')
    os.makedirs(plots_dir, exist_ok=True)

    # Load and explore dataset
    print(f"\n{'='*60}")
    print("LOADING RML22.01A DATASET")
    print(f"{'='*60}")

    start_time = time.time()
    print(f"Loading dataset metadata from {args.dataset_path}...")
    # Quick load to check dataset availability
    data = load_radioml_2022_data(args.dataset_path)
    if data is None:
        print("Failed to load dataset. Exiting.")
        return
    print(f"Dataset metadata loaded in {time.time() - start_time:.2f} seconds")

    # Explore dataset
    if args.mode in ['explore', 'all']:
        print(f"\n{'='*60}")
        print("EXPLORING RML22.01A DATASET")
        print(f"{'='*60}")
        mods, snrs = explore_dataset_2022(args.dataset_path, sample_size=20000)
        plot_signal_examples_2022(args.dataset_path, mods, snrs, os.path.join(args.output_dir, 'exploration'))

    # Prepare data
    if args.mode in ['train', 'evaluate', 'all', 'resume']:
        print(f"\n{'='*60}")
        print("PREPARING RML22.01A DATA")
        print(f"{'='*60}")

        print("Using stratified splitting by (modulation type, SNR) combinations...")
        if args.max_samples_per_class_snr:
            print(f"Limiting to {args.max_samples_per_class_snr} samples per (class, SNR) combination")

        start_time = time.time()
        X_train, X_val, X_test, y_train, y_val, y_test, snr_train, snr_val, snr_test, mods = prepare_data_by_snr_stratified_2022(
            args.dataset_path,
            augment_data=args.augment_data,
            denoising_method=args.denoising_method,
            denoised_cache_dir=args.denoised_cache_dir,
            max_samples_per_class_snr=args.max_samples_per_class_snr
        )

        if X_train is None:
            print("Failed to prepare data. Exiting.")
            return

        print(f"Data preparation completed in {time.time() - start_time:.2f} seconds")
        print(f"Final dataset sizes:")
        print(f"  Training: {X_train.shape[0]:,} samples")
        print(f"  Validation: {X_val.shape[0]:,} samples")
        print(f"  Test: {X_test.shape[0]:,} samples")

    # Training
    if args.mode in ['train', 'all']:
        print(f"\n{'='*60}")
        print("TRAINING SELECTED MODELS ON RML22.01A")
        print(f"{'='*60}")

        # Generate file suffix based on denoising method and data augmentation
        suffix = get_file_suffix_2022(args.denoising_method, args.augment_data)
        suffix += "_stratified"

        input_shape = X_train.shape[1:]
        num_classes = len(mods)

        print(f"Input shape: {input_shape}")
        print(f"Number of classes: {num_classes}")
        print(f"Models to train: {selected_models}")

        # Train selected models
        train_selected_models_2022(
            selected_models, X_train, y_train, X_val, y_val,
            input_shape, num_classes, models_dir, plots_dir,
            suffix, args.batch_size, args.epochs, snr_train, snr_val
        )

    # Resume Training
    if args.mode == 'resume':
        print(f"\n{'='*60}")
        print("RESUMING TRAINING FROM LAST CHECKPOINT ON RML22.01A")
        print(f"{'='*60}")

        # Generate file suffix based on denoising method and data augmentation
        suffix = get_file_suffix_2022(args.denoising_method, args.augment_data)
        suffix += "_stratified"

        input_shape = X_train.shape[1:]
        num_classes = len(mods)

        print(f"Input shape: {input_shape}")
        print(f"Number of classes: {num_classes}")
        print(f"Models to resume: {selected_models}")

        # Resume training for selected models
        resume_training_selected_models_2022(
            selected_models, X_train, y_train, X_val, y_val,
            input_shape, num_classes, models_dir, plots_dir,
            suffix, args.batch_size, args.epochs
        )

    # Evaluation
    if args.mode in ['evaluate', 'all']:
        print(f"\n{'='*60}")
        print("EVALUATING SELECTED MODELS ON RML22.01A")
        print(f"{'='*60}")

        # Generate file suffix for evaluation (always includes stratified)
        suffix = get_file_suffix_2022(args.denoising_method, args.augment_data)
        suffix += "_stratified"

        print(f"Models to evaluate: {selected_models}")

        # Evaluate selected models
        evaluate_selected_models_2022(
            selected_models, X_test, y_test, snr_test, mods,
            models_dir, results_dir, suffix
        )

    print(f"\n{'='*60}")
    print("ALL OPERATIONS ON RML22.01A COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print(f"Processed models: {selected_models}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()