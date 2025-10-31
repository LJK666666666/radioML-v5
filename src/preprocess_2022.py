#!/usr/bin/env python3
"""
Preprocessing utilities for RML22.01A dataset

Modified from preprocess.py to handle RML22.01A specific format and requirements
"""

import os
import pickle
import hashlib
import numpy as np
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical


def create_denoised_filename_2022(denoising_method, specific_snrs=None, max_samples_per_class_snr=None):
    """
    Create a unique filename for denoised 2022 dataset based on parameters.
    Args:
        denoising_method (str): The denoising method used
        specific_snrs (list): List of specific SNRs used
        max_samples_per_class_snr (int): Maximum samples per (class, SNR) combination
    Returns:
        str: Unique filename for the denoised dataset
    """
    # Create a string representing the configuration
    config_str = f"method_{denoising_method}"

    if specific_snrs is not None:
        snrs_str = "_".join(map(str, sorted(specific_snrs)))
        config_str += f"_snrs_{snrs_str}"
    else:
        config_str += "_snrs_all"

    # Include max_samples_per_class_snr in the configuration
    if max_samples_per_class_snr is not None:
        config_str += f"_maxsamples_{max_samples_per_class_snr}"
    else:
        config_str += "_maxsamples_all"

    # Create hash of the configuration for shorter filename
    config_hash = hashlib.md5(config_str.encode()).hexdigest()[:12]

    return f"denoised_data_2022_{denoising_method}_{config_hash}.pkl"


def save_denoised_dataset_2022(X_all, y_all, snr_values_all, filename, denoised_dir):
    """
    Save denoised 2022 dataset to file.
    Args:
        X_all (np.ndarray): Denoised feature data
        y_all (np.ndarray): Labels (integer encoded)
        snr_values_all (np.ndarray): SNR values
        filename (str): Filename to save to
        denoised_dir (str): Directory to save in
    """
    os.makedirs(denoised_dir, exist_ok=True)
    filepath = os.path.join(denoised_dir, filename)

    denoised_data = {
        'X': X_all,
        'y': y_all,
        'snr': snr_values_all
    }

    with open(filepath, 'wb') as f:
        pickle.dump(denoised_data, f)

    print(f"Denoised dataset saved to: {filepath}")
    print(f"Dataset size: X={X_all.shape}, y={y_all.shape}, snr={snr_values_all.shape}")


def load_denoised_dataset_2022(filename, denoised_dir):
    """
    Load denoised 2022 dataset from file.
    Args:
        filename (str): Filename to load from
        denoised_dir (str): Directory to load from
    Returns:
        tuple: (X_all, y_all, snr_values_all) or None if file not found
    """
    filepath = os.path.join(denoised_dir, filename)

    if not os.path.exists(filepath):
        return None

    try:
        with open(filepath, 'rb') as f:
            denoised_data = pickle.load(f)

        X_all = denoised_data['X']
        y_all = denoised_data['y']
        snr_values_all = denoised_data['snr']

        print(f"Denoised dataset loaded from: {filepath}")
        print(f"Dataset size: X={X_all.shape}, y={y_all.shape}, snr={snr_values_all.shape}")

        return X_all, y_all, snr_values_all

    except Exception as e:
        print(f"Error loading denoised dataset from {filepath}: {e}")
        return None


def prepare_data_by_snr_stratified_2022(dataset_path, augment_data=False, denoising_method='none',
                                       denoised_cache_dir='../denoised_datasets', max_samples_per_class_snr=None):
    """
    Prepare RML22.01A data with stratified splitting by (modulation, SNR) combinations.

    Args:
        dataset_path (str): Path to RML22.01A dataset file
        augment_data (bool): Whether to apply data augmentation
        denoising_method (str): Denoising method to apply ('none', 'gpr', 'efficient_gpr_per_sample')
        denoised_cache_dir (str): Directory for caching denoised datasets
        max_samples_per_class_snr (int): Maximum samples per (class, SNR) combination

    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test, snr_train, snr_val, snr_test, mods)
    """

    # Load dataset
    try:
        with open(dataset_path, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

    # Extract modulation types and SNRs
    mods = list(set([key[0] for key in data.keys()]))
    snrs = list(set([key[1] for key in data.keys()]))
    mods.sort()
    snrs.sort()

    print(f"Dataset loaded: {len(data.keys())} unique (modulation, SNR) combinations")

    # Apply denoising if specified
    if denoising_method != 'none':
        print(f"Applying {denoising_method} denoising...")

        # Check for cached denoised data
        denoised_filename = create_denoised_filename_2022(denoising_method, None, max_samples_per_class_snr)
        denoised_result = load_denoised_dataset_2022(denoised_filename, denoised_cache_dir)

        if denoised_result is not None:
            X_all, y_all, snr_values_all = denoised_result
        else:
            print("Denoising data (this may take a while)...")
            # Convert to arrays for denoising
            X_list, y_list, snr_list = [], [], []
            for mod_idx, mod in enumerate(mods):
                for snr in snrs:
                    if (mod, snr) in data:
                        mod_data = data[(mod, snr)]
                        n_samples = len(mod_data)

                        if max_samples_per_class_snr and n_samples > max_samples_per_class_snr:
                            mod_data = mod_data[:max_samples_per_class_snr]
                            n_samples = max_samples_per_class_snr

                        X_list.append(mod_data)
                        y_list.extend([mod_idx] * n_samples)
                        snr_list.extend([snr] * n_samples)

            X_combined = np.vstack(X_list)
            y_combined = np.array(y_list)
            snr_combined = np.array(snr_list)

            if denoising_method == 'gpr':
                from gpr import apply_gpr_denoising
                X_all = apply_gpr_denoising(X_combined, y_combined, snr_combined, mods)
            elif denoising_method == 'efficient_gpr_per_sample':
                # from efficient_gpr_per_sample_2022 import apply_efficient_gpr_denoising_per_sample
                from efficient_gpr_per_sample import apply_efficient_gpr_denoising_per_sample
                X_all = apply_efficient_gpr_denoising_per_sample(X_combined, y_combined, snr_combined, mods)
            elif denoising_method == 'sliding_window_gpr':
                from efficient_gpr_sliding_window import apply_sliding_window_gpr_denoising_per_sample
                X_all = apply_sliding_window_gpr_denoising_per_sample(X_combined, y_combined, snr_combined, mods)
            elif denoising_method == 'half_gpr':
                # Only denoise samples with SNR < 0, keep original for SNR >= 0
                from efficient_gpr_per_sample_2022 import apply_efficient_gpr_denoising_per_sample
                print("Applying half_gpr: denoising SNR<0 samples only...")

                # Split data by SNR threshold
                low_snr_mask = snr_combined < 0
                high_snr_mask = snr_combined >= 0

                # Apply denoising only to low SNR samples
                X_low_snr = X_combined[low_snr_mask]
                y_low_snr = y_combined[low_snr_mask]
                snr_low = snr_combined[low_snr_mask]

                print(f"Denoising {np.sum(low_snr_mask)} samples with SNR < 0...")
                X_low_snr_denoised = apply_efficient_gpr_denoising_per_sample(X_low_snr, y_low_snr, snr_low, mods)

                # Keep original high SNR samples
                X_high_snr = X_combined[high_snr_mask]
                print(f"Keeping {np.sum(high_snr_mask)} original samples with SNR >= 0")

                # Combine denoised low SNR and original high SNR
                X_all = np.zeros_like(X_combined)
                X_all[low_snr_mask] = X_low_snr_denoised
                X_all[high_snr_mask] = X_high_snr
            else:
                X_all = X_combined

            y_all = y_combined
            snr_values_all = snr_combined

            # Cache denoised data
            save_denoised_dataset_2022(X_all, y_all, snr_values_all, denoised_filename, denoised_cache_dir)
    else:
        print("No denoising method applied.")
        # Convert to arrays
        X_list, y_list, snr_list = [], [], []
        for mod_idx, mod in enumerate(mods):
            for snr in snrs:
                if (mod, snr) in data:
                    mod_data = data[(mod, snr)]
                    n_samples = len(mod_data)

                    if max_samples_per_class_snr and n_samples > max_samples_per_class_snr:
                        mod_data = mod_data[:max_samples_per_class_snr]
                        n_samples = max_samples_per_class_snr

                    X_list.append(mod_data)
                    y_list.extend([mod_idx] * n_samples)
                    snr_list.extend([snr] * n_samples)

        X_all = np.vstack(X_list)
        y_all = np.array(y_list)
        snr_values_all = np.array(snr_list)

    # Apply data augmentation if specified
    if augment_data:
        print("Applying data augmentation (11 rotations, 30-degree increments)...")
        try:
            from data_augmentation import apply_rotation_augmentation
            X_all, y_all, snr_values_all = apply_rotation_augmentation(X_all, y_all, snr_values_all)
        except ImportError:
            print("Warning: data_augmentation module not available. Skipping augmentation.")

    print("Performing stratified split by (modulation, SNR) combinations...")

    # Create (modulation, SNR) combination labels for stratification
    mod_snr_combinations = list(zip(y_all, snr_values_all))
    unique_combinations = list(set(mod_snr_combinations))
    print(f"Successfully stratified by {len(unique_combinations)} (modulation, SNR) combinations")

    # Stratified split: 60% train, 20% val, 20% test
    X_train, X_temp, y_train, y_temp, snr_train, snr_temp = train_test_split(
        X_all, y_all, snr_values_all,
        test_size=0.4, random_state=42, stratify=mod_snr_combinations
    )

    temp_combinations = list(zip(y_temp, snr_temp))
    X_val, X_test, y_val, y_test, snr_val, snr_test = train_test_split(
        X_temp, y_temp, snr_temp,
        test_size=0.5, random_state=42, stratify=temp_combinations
    )

    print("Successfully applied stratified validation split")

    # Convert labels to categorical
    num_classes = len(mods)
    y_train = to_categorical(y_train, num_classes)
    y_val = to_categorical(y_val, num_classes)
    y_test = to_categorical(y_test, num_classes)

    print(f"Stratified Training set: {X_train.shape}, {y_train.shape}, SNR array: {snr_train.shape}")
    print(f"Stratified Validation set: {X_val.shape}, {y_val.shape}, SNR array: {snr_val.shape}")
    print(f"Stratified Test set: {X_test.shape}, {y_test.shape}, SNR array: {snr_test.shape}")

    return X_train, X_val, X_test, y_train, y_val, y_test, snr_train, snr_val, snr_test, mods


if __name__ == "__main__":
    # Test data loading
    dataset_path = '../data/RML22.01A'
    result = prepare_data_by_snr_stratified_2022(dataset_path, max_samples_per_class_snr=100)
    if result:
        X_train, X_val, X_test, y_train, y_val, y_test, snr_train, snr_val, snr_test, mods = result
        print(f"Data preparation test successful!")
        print(f"Modulation types: {mods}")