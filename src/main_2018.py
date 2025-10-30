#!/usr/bin/env python3
"""
Usage examples:
python main_2018.py --models resnet cnn1d --mode train
python main_2018.py --models hybrid_complex_resnet --mode evaluate
python main_2018.py --models cnn2d complex_nn --mode all --epochs 100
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

# Import project modules - adapted for 2018 dataset
from explore_dataset_2018 import load_radioml_2018_metadata, explore_dataset_2018, plot_signal_examples_2018
from preprocess_2018 import prepare_data_by_snr_stratified_2018, MODULATION_CLASSES_2018
from train import train_model, plot_training_history
from models import (
    build_cnn1d_model, build_cnn2d_model, build_resnet_model, build_complex_nn_model,
    get_callbacks,
    build_hybrid_complex_resnet_model, build_lightweight_hybrid_model,
    # AMC-Net model
    build_amcnet_model,
    # ULCNN models
    build_mcldnn_model, build_scnn_model, build_mcnet_model, build_pet_model, build_ulcnn_model,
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
    """设置随机种子以确保实验可重复性"""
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
        # Use all available GPUs
        print("Using all available GPUs")
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(f"GPU configuration error: {e}")
    else:
        # Use specific GPU(s)
        try:
            gpu_ids = [int(x.strip()) for x in gpu_id.split(',')]
            selected_gpus = [gpus[i] for i in gpu_ids if i < len(gpus)]

            if not selected_gpus:
                print(f"Invalid GPU ID(s): {gpu_id}. Using all available GPUs.")
                selected_gpus = gpus

            # Set visible devices
            tf.config.set_visible_devices(selected_gpus, 'GPU')
            print(f"Using GPU(s): {[gpu.name for gpu in selected_gpus]}")

            # Enable memory growth for selected GPUs
            for gpu in selected_gpus:
                tf.config.experimental.set_memory_growth(gpu, True)

        except (ValueError, IndexError) as e:
            print(f"Error parsing GPU ID '{gpu_id}': {e}")
            print("Using all available GPUs")
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(f"GPU configuration error: {e}")
            print("Note: GPU configuration must be set before creating any operations")


def get_file_suffix_2018(denoising_method, augment_data):
    """Generate suffix for file names based on denoising method and data augmentation for 2018 dataset"""
    suffix = "_2018"  # Always include 2018 identifier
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
                cos_function,
                sin_function,
                transpose_function,
                extract_i_2016,
                extract_q_2016,
                extract_i_2018,
                extract_q_2018,
                legacy_cos_lambda,
                legacy_sin_lambda,
                legacy_transpose_lambda,
                legacy_extract_i_lambda,
                legacy_extract_q_lambda,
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
                'sqrt_init': sqrt_init,
            })

        return custom_objects
    elif model_name in amcnet_models:
        # AMC-Net custom objects
        from model.amcnet_model import (
            Conv_Block, MultiScaleModule, TinyMLP, AdaCorrModule, FeaFusionModule
        )
        custom_objects = {
            'Conv_Block': Conv_Block,
            'MultiScaleModule': MultiScaleModule,
            'TinyMLP': TinyMLP,
            'AdaCorrModule': AdaCorrModule,
            'FeaFusionModule': FeaFusionModule,
        }
        return custom_objects
    return None


def evaluate_model_variants_2018(model_name, model_base_path, X_test, y_test, snr_test, mods, results_dir, suffix="", custom_objects=None):
    """
    Evaluate both the best model and the last epoch model for a given model type for 2018 dataset.

    Args:
        model_name: Name of the model type (e.g., 'cnn1d', 'resnet')
        model_base_path: Base path without extension (e.g., '/path/models/cnn1d_model_2018')
        X_test, y_test, snr_test, mods: Test data and metadata
        results_dir: Directory to save evaluation results
        suffix: File suffix for distinguishing denoising method and augmentation (e.g., '_2018_gpr_augment')
        custom_objects: Custom objects needed for model loading (optional)
    """
    # Standard Keras model evaluation
    best_model_path = model_base_path + ".keras"
    if os.path.exists(best_model_path):
        print(f"\nEvaluating {model_name} Model (Best) for 2018 dataset...")
        try:
            if custom_objects:
                best_model = tf.keras.models.load_model(best_model_path, custom_objects=custom_objects)
            else:
                best_model = tf.keras.models.load_model(best_model_path)
            print(f"Successfully loaded best model from {best_model_path}")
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
        print(f"\nEvaluating {model_name} Model (Last Epoch) for 2018 dataset...")
        try:
            if custom_objects:
                last_model = tf.keras.models.load_model(last_model_path, custom_objects=custom_objects)
            else:
                last_model = tf.keras.models.load_model(last_model_path)
            print(f"Successfully loaded last epoch model from {last_model_path}")
            evaluate_by_snr(
                last_model,
                X_test, y_test, snr_test, mods,
                os.path.join(results_dir, f'{model_name}_evaluation_results_last{suffix}')
            )
        except Exception as e:
            print(f"Error loading or evaluating last model {last_model_path}: {e}")
    else:
        print(f"Last model {last_model_path} not found for evaluation.")


def get_available_models():
    """Return list of all available model types"""
    return [
        'cnn1d', 'cnn2d', 'resnet', 'complex_nn',
        'hybrid_complex_resnet', 'lightweight_hybrid',
        # AMC-Net model
        'amcnet',
        # ULCNN models
        'mcldnn', 'scnn', 'mcnet', 'pet', 'ulcnn',
        # New ultra-lightweight hybrid models
        'ultra_lightweight_hybrid', 'micro_lightweight_hybrid'
    ]


def convert_data_format_for_model(X_data, model_name):
    """
    Convert data format to match model expectations.

    Args:
        X_data: Input data, currently in 2018 format (samples, seq_len, 2)
        model_name: Name of the model

    Returns:
        Converted data in the format expected by the model
    """
    # Models that expect 2016 format (samples, 2, seq_len)
    models_expecting_2016_format = ['pet', 'mcldnn', 'ulcnn', 'scnn', 'mcnet']

    if model_name in models_expecting_2016_format:
        # Convert from (samples, seq_len, 2) to (samples, 2, seq_len)
        print(f"🔄 Converting data format for {model_name}: (samples, {X_data.shape[1]}, 2) -> (samples, 2, {X_data.shape[1]})")
        return np.transpose(X_data, (0, 2, 1))
    else:
        # Models that work with 2018 format or are format-agnostic
        print(f"✅ Using original data format for {model_name}: {X_data.shape}")
        return X_data


def expand_model_selection(selected_models):
    expanded_models = []

    for model in selected_models:
        expanded_models.append(model)

    return expanded_models


def apply_gradient_clipping(model, clip_norm=None, clip_value=None):
    """Update the model's optimizer with gradient clipping settings."""
    optimizer = getattr(model, 'optimizer', None)

    if optimizer is None:
        print("⚠️  Model optimizer not set; skipping gradient clipping.")
        return

    applied = []

    effective_clip_norm = clip_norm if (clip_norm is not None and clip_norm > 0) else None
    effective_clip_value = clip_value if (clip_value is not None and clip_value > 0) else None

    if effective_clip_norm is not None:
        optimizer.clipnorm = effective_clip_norm
        applied.append(f"clip_norm={effective_clip_norm}")

    if effective_clip_value is not None:
        optimizer.clipvalue = effective_clip_value
        applied.append(f"clip_value={effective_clip_value}")

    if applied:
        print(f"✅ Applied gradient clipping ({', '.join(applied)}) to optimizer {optimizer.__class__.__name__}.")
    else:
        print("ℹ️  Gradient clipping disabled (no clip values provided).")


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
        # New ultra-lightweight hybrid models
        'ultra_lightweight_hybrid': build_ultra_lightweight_hybrid_model,
        'micro_lightweight_hybrid': build_micro_lightweight_hybrid_model,
    }

    # Handle standard models
    if model_name in model_builders:
        return model_builders[model_name](input_shape, num_classes)

    else:
        raise ValueError(f"Unknown model name: {model_name}")


def train_selected_models_2018(selected_models, X_train, y_train, X_val, y_val, input_shape, num_classes,
                         models_dir, plots_dir, suffix, batch_size, epochs,
                         clip_norm=None, clip_value=None):
    """Train all selected models for 2018 dataset"""

    for model_name in selected_models:
        print(f"\n{'='*60}")
        print(f"Training {model_name.upper()} Model on RML2018.01a...")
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

            # Apply gradient clipping before training
            apply_gradient_clipping(model, clip_norm, clip_value)

            # Train model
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

            print(f"Successfully completed training for {model_name} on RML2018.01a")

        except Exception as e:
            print(f"Error training {model_name}: {e}")
            continue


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


def append_to_training_log(log_file_path, new_epochs_data, existing_log_data=None):
    """Append new training data to existing log files"""
    try:
        if log_file_path.endswith('.json'):
            if existing_log_data is None:
                # Create new log structure
                log_data = {
                    "model_name": os.path.basename(log_file_path).replace('_detailed_log.json', ''),
                    "training_start_time": datetime.now().isoformat(),
                    "total_training_time": None,
                    "epochs": []
                }
            else:
                log_data = existing_log_data

            # Append new epochs
            for epoch_data in new_epochs_data:
                log_data['epochs'].append(epoch_data)

            # Update total training time
            log_data['total_training_time'] = None  # Will be updated by train module

            with open(log_file_path, 'w') as f:
                json.dump(log_data, f, indent=2)

        elif log_file_path.endswith('.csv'):
            # For CSV, append new rows
            import pandas as pd
            df_new = pd.DataFrame(new_epochs_data)

            if os.path.exists(log_file_path):
                df_new.to_csv(log_file_path, mode='a', header=False, index=False)
            else:
                df_new.to_csv(log_file_path, index=False)

    except Exception as e:
        print(f"Warning: Could not append to training log {log_file_path}: {e}")


def resume_training_selected_models_2018(selected_models, X_train, y_train, X_val, y_val, input_shape, num_classes,
                                        models_dir, plots_dir, suffix, batch_size, epochs,
                                        clip_norm=None, clip_value=None):
    """Resume training for selected models from last checkpoint"""

    for model_name in selected_models:
        print(f"\n{'='*60}")
        print(f"Resuming Training for {model_name.upper()} Model on RML2018.01a...")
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
                # Reshape data for 2D model - add channel dimension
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

            # Apply gradient clipping before resuming training
            apply_gradient_clipping(model, clip_norm, clip_value)

            # Resume training
            from train import train_model_resume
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

            print(f"Successfully resumed and completed training for {model_name} on RML2018.01a")

        except Exception as e:
            print(f"Error resuming training for {model_name}: {e}")
            continue


def evaluate_selected_models_2018(selected_models, X_test, y_test, snr_test, mods,
                           models_dir, results_dir, suffix):
    """Evaluate all selected models for 2018 dataset"""

    # Enable unsafe deserialization for models with custom layers
    tf.keras.config.enable_unsafe_deserialization()

    for model_name in selected_models:
        print(f"\n{'='*60}")
        print(f"Evaluating {model_name.upper()} Model on RML2018.01a...")
        print(f"{'='*60}")

        try:
            # Convert data format for model compatibility
            X_test_model = convert_data_format_for_model(X_test, model_name)

            # Handle special data preparation for CNN2D evaluation
            if model_name == 'cnn2d':
                X_test_model = X_test_model.reshape(X_test_model.shape[0], X_test_model.shape[1], X_test_model.shape[2], 1)

            # Get custom objects if needed
            custom_objects = get_custom_objects_for_model(model_name)

            # Get model base path
            model_base_path = os.path.join(models_dir, f"{model_name}_model{suffix}")

            # Evaluate model variants (best and last)
            evaluate_model_variants_2018(
                model_name, model_base_path, X_test_model, y_test, snr_test, mods,
                results_dir, suffix, custom_objects
            )

            print(f"Successfully completed evaluation for {model_name} on RML2018.01a")

        except Exception as e:
            print(f"Error evaluating {model_name}: {e}")
            continue


def validate_model_selection(selected_models):
    """Validate that all selected models are available"""
    available_models = get_available_models()
    invalid_models = []

    for model in selected_models:
        if model not in available_models:
            invalid_models.append(model)

    if invalid_models:
        print(f"Error: Invalid model(s) selected: {invalid_models}")
        print(f"Available models: {available_models}")
        return False

    return True


def main():
    parser = argparse.ArgumentParser(
        description='RadioML 2018.01a Signal Classification with Flexible Model Selection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --models resnet cnn1d --mode train
  %(prog)s --models hybrid_complex_resnet --mode evaluate
  %(prog)s --models cnn2d complex_nn --mode all --epochs 100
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

    parser.add_argument('--dataset_path', type=str, default='../data/RML2018.01a/GOLD_XYZ_OSC.0001_1024.hdf5',
                        help='Path to the RML2018.01a dataset')

    parser.add_argument('--output_dir', type=str, default='../output_2018',
                        help='Directory for outputs')

    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')

    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for training')

    parser.add_argument('--clip_norm', type=float, default=-1.0,
                        help='Gradient clipping norm threshold (set <=0 to disable)')

    parser.add_argument('--clip_value', type=float, default=None,
                        help='Gradient clipping value threshold (set <=0 or omit to disable)')

    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility')

    parser.add_argument('--augment_data', action='store_true',
                        help='Enable data augmentation for training data (3 rotations: 90, 180, 270 degrees)')

    parser.add_argument('--denoising_method', type=str, default='efficient_gpr_per_sample',
                        choices=['gpr', 'efficient_gpr_per_sample', 'none'],
                        help='Denoising method to apply to the signals (gpr, efficient_gpr_per_sample, none)')

    parser.add_argument('--denoised_cache_dir', type=str, default='../denoised_datasets_2018',
                        help='Directory to save/load cached denoised datasets for 2018 data')

    parser.add_argument('--gpu_id', type=str, default=None,
                        help='GPU device ID to use for training (e.g., "0", "1", "0,1" for multiple GPUs). If not specified, uses all available GPUs.')

    parser.add_argument('--processing_batch_size', type=int, default=10000,
                        help='Batch size for loading and processing the large 2018 dataset (to manage memory)')

    parser.add_argument('--max_samples_per_class_snr', type=int, default=None,
                        help='Maximum number of samples per (modulation class, SNR) combination. Use this to create smaller datasets for faster training/testing.')

    args = parser.parse_args()

    # Validate model selection
    if not validate_model_selection(args.models):
        return

    # Expand model selection
    selected_models = expand_model_selection(args.models)

    print(f"Selected models for processing on RML2018.01a: {selected_models}")
    print(f"Total models selected: {len(selected_models)}")

    # Set random seed
    set_random_seed(args.random_seed)

    # Configure GPU devices
    configure_gpu(args.gpu_id)

    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    models_dir = os.path.join(args.output_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    results_dir = os.path.join(args.output_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    plots_dir = os.path.join(args.output_dir, 'training_plots')
    os.makedirs(plots_dir, exist_ok=True)

    # Load dataset metadata
    print(f"\n{'='*60}")
    print("LOADING RML2018.01a DATASET METADATA")
    print(f"{'='*60}")
    print(f"Loading dataset metadata from {args.dataset_path}...")
    start_time = time.time()
    metadata = load_radioml_2018_metadata(args.dataset_path)
    if metadata is None:
        print("Failed to load dataset metadata. Exiting.")
        return
    print(f"Dataset metadata loaded in {time.time() - start_time:.2f} seconds")

    # Explore dataset
    if args.mode in ['explore', 'all']:
        print(f"\n{'='*60}")
        print("EXPLORING RML2018.01a DATASET")
        print(f"{'='*60}")
        mods, snrs = explore_dataset_2018(args.dataset_path, sample_size=20000)
        plot_signal_examples_2018(args.dataset_path, mods, snrs, os.path.join(args.output_dir, 'exploration'))

    # Prepare data
    if args.mode in ['train', 'evaluate', 'all', 'resume']:
        print(f"\n{'='*60}")
        print("PREPARING RML2018.01a DATA")
        print(f"{'='*60}")

        print("Using stratified splitting by (modulation type, SNR) combinations...")
        print(f"Processing batch size: {args.processing_batch_size}")
        if args.max_samples_per_class_snr:
            print(f"Limiting to {args.max_samples_per_class_snr} samples per (class, SNR) combination")

        X_train, X_val, X_test, y_train, y_val, y_test, snr_train, snr_val, snr_test, mods = prepare_data_by_snr_stratified_2018(
            args.dataset_path,
            augment_data=args.augment_data,
            denoising_method=args.denoising_method,
            denoised_cache_dir=args.denoised_cache_dir,
            batch_size=args.processing_batch_size,
            max_samples_per_class_snr=args.max_samples_per_class_snr
        )

        print(f"Data preparation completed.")
        print(f"Final dataset sizes:")
        print(f"  Training: {X_train.shape[0]:,} samples")
        print(f"  Validation: {X_val.shape[0]:,} samples")
        print(f"  Test: {X_test.shape[0]:,} samples")

    # Training
    if args.mode in ['train', 'all']:
        print(f"\n{'='*60}")
        print("TRAINING SELECTED MODELS ON RML2018.01a")
        print(f"{'='*60}")

        # Generate file suffix based on denoising method and data augmentation
        suffix = get_file_suffix_2018(args.denoising_method, args.augment_data)
        suffix += "_stratified"

        input_shape = X_train.shape[1:]
        num_classes = len(mods)

        print(f"Input shape: {input_shape}")
        print(f"Number of classes: {num_classes}")
        print(f"Models to train: {selected_models}")

        # Train selected models
        train_selected_models_2018(
            selected_models, X_train, y_train, X_val, y_val,
            input_shape, num_classes, models_dir, plots_dir,
            suffix, args.batch_size, args.epochs,
            clip_norm=args.clip_norm, clip_value=args.clip_value
        )

    # Resume Training
    if args.mode == 'resume':
        print(f"\n{'='*60}")
        print("RESUMING TRAINING FROM LAST CHECKPOINT ON RML2018.01a")
        print(f"{'='*60}")

        # Generate file suffix based on denoising method and data augmentation
        suffix = get_file_suffix_2018(args.denoising_method, args.augment_data)
        suffix += "_stratified"

        input_shape = X_train.shape[1:]
        num_classes = len(mods)

        print(f"Input shape: {input_shape}")
        print(f"Number of classes: {num_classes}")
        print(f"Models to resume: {selected_models}")

        # Resume training for selected models
        resume_training_selected_models_2018(
            selected_models, X_train, y_train, X_val, y_val,
            input_shape, num_classes, models_dir, plots_dir,
            suffix, args.batch_size, args.epochs,
            clip_norm=args.clip_norm, clip_value=args.clip_value
        )

    # Evaluation
    if args.mode in ['evaluate', 'all']:
        print(f"\n{'='*60}")
        print("EVALUATING SELECTED MODELS ON RML2018.01a")
        print(f"{'='*60}")

        # Generate file suffix for evaluation (always includes stratified)
        suffix = get_file_suffix_2018(args.denoising_method, args.augment_data)
        suffix += "_stratified"

        print(f"Models to evaluate: {selected_models}")

        # Evaluate selected models
        evaluate_selected_models_2018(
            selected_models, X_test, y_test, snr_test, mods,
            models_dir, results_dir, suffix
        )

    print(f"\n{'='*60}")
    print("ALL OPERATIONS ON RML2018.01a COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print(f"Processed models: {selected_models}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
