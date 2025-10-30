import numpy as np
import h5py
import pickle
import os
import hashlib
import sys
from sklearn.model_selection import train_test_split
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic
from scipy.stats import norm
from keras.utils import to_categorical

# Add gpr directory to path for efficient GPR import
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'gpr'))

# RML2018.01a modulation classes
MODULATION_CLASSES_2018 = [
    "OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK",
    "16APSK", "32APSK", "64APSK", "128APSK", "16QAM", "32QAM", "64QAM",
    "128QAM", "256QAM", "AM-SSB-WC", "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC",
    "FM", "GMSK", "OQPSK"
]

# Helper functions for saving/loading denoised datasets
def create_denoised_filename_2018(denoising_method, specific_snrs=None, max_samples_per_class_snr=None):
    """
    Create a unique filename for denoised 2018 dataset based on parameters.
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

    return f"denoised_data_2018_{denoising_method}_{config_hash}.pkl"

def save_denoised_dataset_2018(X_all, y_all, snr_values_all, filename, denoised_dir):
    """
    Save denoised 2018 dataset to file.
    Args:
        X_all (np.ndarray): Denoised feature data
        y_all (np.ndarray): Labels (one-hot encoded)
        snr_values_all (np.ndarray): SNR values
        filename (str): Filename to save to
        denoised_dir (str): Directory to save in
    """
    os.makedirs(denoised_dir, exist_ok=True)
    filepath = os.path.join(denoised_dir, filename)

    data_to_save = {
        'X_all': X_all,
        'y_all': y_all,
        'snr_values_all': snr_values_all
    }

    print(f"Saving denoised 2018 dataset to {filepath}...")
    with open(filepath, 'wb') as f:
        pickle.dump(data_to_save, f)
    print(f"Denoised 2018 dataset saved successfully.")

def load_denoised_dataset_2018(filename, denoised_dir):
    """
    Load denoised 2018 dataset from file.
    Args:
        filename (str): Filename to load from
        denoised_dir (str): Directory to load from
    Returns:
        tuple: (X_all, y_all, snr_values_all) or None if file doesn't exist
    """
    filepath = os.path.join(denoised_dir, filename)

    if not os.path.exists(filepath):
        return None

    print(f"Loading existing denoised 2018 dataset from {filepath}...")
    try:
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        X_all = data['X_all']
        y_all = data['y_all']
        snr_values_all = data['snr_values_all']

        print(f"Denoised 2018 dataset loaded successfully. Shape: {X_all.shape}")
        return X_all, y_all, snr_values_all

    except Exception as e:
        print(f"Error loading denoised 2018 dataset: {e}")
        return None

# Gaussian Process Regression Functions (same as original)
def calculate_power(i_component, q_component):
    """Calculate the power of the signal from I and Q components."""
    return np.mean(i_component**2 + q_component**2)

def estimate_noise_std(signal_power, snr_db):
    """Estimate noise standard deviation from signal power and SNR."""
    snr_linear = 10**(snr_db / 10)
    noise_power = signal_power / (snr_linear + 1)
    return np.sqrt(noise_power / 2)

def apply_gp_regression(complex_signal, noise_std, kernel_name='rbf', length_scale=50, matern_nu=1.5, rational_quadratic_alpha=1.0):
    """
    Apply Gaussian Process Regression to denoise a complex signal.
    Args:
        complex_signal (np.ndarray): Array of complex numbers representing the signal.
        noise_std (float): Estimated standard deviation of the noise.
        kernel_name (str): Type of kernel ('rbf', 'matern', 'rational_quadratic').
        length_scale (float): Length scale parameter for RBF, Matern, RationalQuadratic kernels.
        matern_nu (float): Nu parameter for Matern kernel.
        rational_quadratic_alpha (float): Alpha parameter for RationalQuadratic kernel.
    Returns:
        np.ndarray: Denoised complex signal.
    """
    X = np.arange(len(complex_signal)).reshape(-1, 1)
    y_real = complex_signal.real
    y_imag = complex_signal.imag

    # Kernel selection
    if kernel_name.lower() == 'rbf':
        kernel = RBF(length_scale=length_scale, length_scale_bounds="fixed")
    elif kernel_name.lower() == 'matern':
        kernel = Matern(length_scale=length_scale, nu=matern_nu, length_scale_bounds="fixed")
    elif kernel_name.lower() == 'rational_quadratic':
        kernel = RationalQuadratic(length_scale=length_scale, alpha=rational_quadratic_alpha, length_scale_bounds="fixed")
    else:
        print(f"Warning: Kernel '{kernel_name}' not recognized. Using RBF kernel as default.")
        kernel = RBF(length_scale=length_scale, length_scale_bounds="fixed")

    # Apply GPR to the real part
    gpr_real = GaussianProcessRegressor(kernel=kernel, alpha=noise_std**2, normalize_y=True)
    gpr_real.fit(X, y_real)
    y_real_denoised, _ = gpr_real.predict(X, return_std=True)

    # Apply GPR to the imaginary part
    gpr_imag = GaussianProcessRegressor(kernel=kernel, alpha=noise_std**2, normalize_y=True)
    gpr_imag.fit(X, y_imag)
    y_imag_denoised, _ = gpr_imag.predict(X, return_std=True)

    return y_real_denoised + 1j * y_imag_denoised

def augment_iq_data_2018(X_data, theta_rad):
    """
    Augment I/Q data by rotating the I and Q channels for 2018 dataset.
    Args:
        X_data: Input data of shape (num_samples, 1024, 2) - different from 2016 format
        theta_rad: Rotation angle in radians
    Returns:
        Augmented data of the same shape as X_data
    """
    I_original = X_data[:, :, 0]  # Shape: (num_samples, 1024)
    Q_original = X_data[:, :, 1]  # Shape: (num_samples, 1024)

    cos_theta = np.cos(theta_rad)
    sin_theta = np.sin(theta_rad)

    I_augmented = I_original * cos_theta - Q_original * sin_theta
    Q_augmented = I_original * sin_theta + Q_original * cos_theta

    X_augmented = np.stack((I_augmented, Q_augmented), axis=2)
    return X_augmented

def load_data_batch_2018(file_path, batch_size=10000, start_idx=0):
    """
    Load a batch of data from RML2018.01a HDF5 file.
    Args:
        file_path: Path to HDF5 file
        batch_size: Number of samples to load
        start_idx: Starting index
    Returns:
        X_batch: Signal data (batch_size, 1024, 2)
        y_batch: One-hot labels (batch_size, 24)
        snr_batch: SNR values (batch_size,)
        actual_size: Actual number of samples loaded
    """
    with h5py.File(file_path, 'r') as f:
        total_samples = f['X'].shape[0]
        end_idx = min(start_idx + batch_size, total_samples)
        actual_size = end_idx - start_idx

        if actual_size <= 0:
            return None, None, None, 0

        X_batch = f['X'][start_idx:end_idx]
        y_batch = f['Y'][start_idx:end_idx]
        snr_batch = f['Z'][start_idx:end_idx].flatten()

        return X_batch, y_batch, snr_batch, actual_size

def get_dataset_info_2018(file_path):
    """Get basic information about the 2018 dataset."""
    with h5py.File(file_path, 'r') as f:
        total_samples = f['X'].shape[0]
        signal_length = f['X'].shape[1]
        num_channels = f['X'].shape[2]
        num_classes = f['Y'].shape[1]

        # Get unique SNR values by reading a small sequential chunk (much faster than random sampling)
        chunk_size = min(10000, total_samples)
        print(f"Reading first {chunk_size} samples to determine SNR range...")
        snr_chunk = f['Z'][:chunk_size].flatten()
        unique_snrs = np.unique(snr_chunk)

        # If we don't have all SNR values, read a few more chunks
        if len(unique_snrs) < 20:  # We expect ~26 SNR values
            print("Reading additional chunks to get complete SNR range...")
            step_size = total_samples // 10  # Read 10 chunks across the dataset
            for i in range(1, 10):
                start_idx = i * step_size
                end_idx = min(start_idx + chunk_size, total_samples)
                if start_idx < total_samples:
                    additional_snrs = f['Z'][start_idx:end_idx].flatten()
                    unique_snrs = np.unique(np.concatenate([unique_snrs, additional_snrs]))
                    if len(unique_snrs) >= 26:  # We have all SNRs
                        break

        print(f"Found {len(unique_snrs)} unique SNR values: {unique_snrs}")

        return {
            'total_samples': total_samples,
            'signal_length': signal_length,
            'num_channels': num_channels,
            'num_classes': num_classes,
            'unique_snrs': unique_snrs
        }

def prepare_data_by_snr_stratified_2018(file_path, test_size=0.2, validation_split=0.2, specific_snrs=None,
                                      augment_data=False, denoising_method='gpr',
                                      denoised_cache_dir='../denoised_datasets_2018',
                                      batch_size=10000, max_samples_per_class_snr=None):
    """
    Organize RML2018.01a data for training and testing with stratified splitting by both modulation type and SNR.
    Uses memory-efficient batch processing to handle the large dataset.

    Args:
        file_path: Path to the HDF5 file
        test_size: Proportion of data to use for testing
        validation_split: Proportion of training data to use for validation
        specific_snrs: List of SNR values to include (None=all)
        augment_data: Boolean flag to enable/disable data augmentation on training set
        denoising_method (str): Denoising method to apply ('gpr', 'efficient_gpr_per_sample', 'none')
        denoised_cache_dir (str): Directory to save/load denoised datasets
        batch_size: Number of samples to process at once to manage memory
        max_samples_per_class_snr: Maximum samples per (class, SNR) combination for balanced sampling

    Returns:
        X_train, X_val, X_test: Training, validation and test data
        y_train, y_val, y_test: Training, validation and test labels
        snr_train, snr_val, snr_test: SNR values for each sample
        classes: List of modulation types
    """
    print(f"Loading RML2018.01a dataset from {file_path}...")

    # Get dataset info
    info = get_dataset_info_2018(file_path)
    total_samples = info['total_samples']
    unique_snrs = info['unique_snrs']

    if specific_snrs is not None:
        unique_snrs = [snr for snr in unique_snrs if snr in specific_snrs]

    print(f"Dataset info: {total_samples:,} total samples, {len(unique_snrs)} SNR values")
    print(f"SNR range: {unique_snrs[0]} to {unique_snrs[-1]} dB")
    if max_samples_per_class_snr is not None:
        print(f"🔄 Limiting to maximum {max_samples_per_class_snr} samples per (class, SNR) combination")
    else:
        print("⚠️  No sample limit applied - processing ALL data")

    # Check for cached denoised data
    if denoising_method.lower() != 'none':
        denoised_filename = create_denoised_filename_2018(denoising_method, specific_snrs, max_samples_per_class_snr)
        print(f"Checking for cached denoised data: {denoised_filename}")

        cached_data = load_denoised_dataset_2018(denoised_filename, denoised_cache_dir)

        if cached_data is not None:
            print("✅ Using cached denoised dataset.")
            X_all, y_all, snr_values_all = cached_data
        else:
            print(f"🔄 No cached data found. Processing dataset with batch loading and {denoising_method} denoising...")
            X_all, y_all, snr_values_all = process_dataset_with_denoising_2018(
                file_path, denoising_method, batch_size, specific_snrs, max_samples_per_class_snr
            )

            # Save processed data
            save_denoised_dataset_2018(X_all, y_all, snr_values_all, denoised_filename, denoised_cache_dir)
    else:
        print("No denoising applied. Loading dataset in batches...")
        X_all, y_all, snr_values_all = load_full_dataset_2018(file_path, batch_size, specific_snrs, max_samples_per_class_snr)

    print(f"Final dataset shape: {X_all.shape}")

    # Create composite labels for stratification
    y_class_indices = np.argmax(y_all, axis=1)
    composite_labels = [f"{MODULATION_CLASSES_2018[cls]}_{snr}" for cls, snr in zip(y_class_indices, snr_values_all)]

    print(f"Created {len(np.unique(composite_labels))} unique (modulation, SNR) combinations")

    # Stratified split
    print("Performing stratified split...")
    try:
        X_train_val, X_test, y_train_val, y_test, snr_train_val, snr_test = train_test_split(
            X_all, y_all, snr_values_all,
            test_size=test_size, random_state=42, stratify=composite_labels
        )
        print(f"Successfully split into train+val ({len(X_train_val):,}) and test ({len(X_test):,}) sets")
    except ValueError as e:
        print(f"Warning: Stratified split failed ({e}). Using random split.")
        X_train_val, X_test, y_train_val, y_test, snr_train_val, snr_test = train_test_split(
            X_all, y_all, snr_values_all, test_size=test_size, random_state=42
        )

    # Split train+val into train and validation
    val_size_adjusted = validation_split / (1 - test_size) if test_size < 1 else 0.5

    if val_size_adjusted > 0 and len(X_train_val) > 0:
        try:
            y_train_val_indices = np.argmax(y_train_val, axis=1)
            comp_train_val = [f"{MODULATION_CLASSES_2018[cls]}_{snr}" for cls, snr in zip(y_train_val_indices, snr_train_val)]

            X_train, X_val, y_train, y_val, snr_train, snr_val = train_test_split(
                X_train_val, y_train_val, snr_train_val,
                test_size=val_size_adjusted, random_state=42, stratify=comp_train_val
            )
            print(f"Split train+val into train ({len(X_train):,}) and val ({len(X_val):,}) sets")
        except ValueError as e:
            print(f"Warning: Stratified validation split failed ({e}). Using random split.")
            X_train, X_val, y_train, y_val, snr_train, snr_val = train_test_split(
                X_train_val, y_train_val, snr_train_val,
                test_size=val_size_adjusted, random_state=42
            )
    else:
        X_train, y_train, snr_train = X_train_val, y_train_val, snr_train_val
        X_val = np.array([]).reshape(0, X_train.shape[1], X_train.shape[2])
        y_val = np.array([]).reshape(0, y_train.shape[1])
        snr_val = np.array([])

    # Data Augmentation for training set
    if augment_data and len(X_train) > 0:
        print(f"Starting data augmentation: 3 rotations at 90-degree increments.")
        X_original = X_train.copy()
        y_original = y_train.copy()
        snr_original = snr_train.copy()

        augmented_X_list = [X_train]
        augmented_y_list = [y_train]
        augmented_snr_list = [snr_train]

        for rotation in [90, 180, 270]:
            print(f"Augmenting training data: rotation {rotation} degrees")
            theta_rad = np.deg2rad(rotation)
            X_aug = augment_iq_data_2018(X_original, theta_rad)

            augmented_X_list.append(X_aug)
            augmented_y_list.append(y_original)
            augmented_snr_list.append(snr_original)

        X_train = np.concatenate(augmented_X_list, axis=0)
        y_train = np.concatenate(augmented_y_list, axis=0)
        snr_train = np.concatenate(augmented_snr_list, axis=0)

        print(f"Training set size after augmentation: {len(X_train):,} (from {len(X_original):,})")

    print(f"Final data shapes:")
    print(f"Training: X={X_train.shape}, y={y_train.shape}, SNR={snr_train.shape}")
    print(f"Validation: X={X_val.shape}, y={y_val.shape}, SNR={snr_val.shape}")
    print(f"Test: X={X_test.shape}, y={y_test.shape}, SNR={snr_test.shape}")

    return X_train, X_val, X_test, y_train, y_val, y_test, snr_train, snr_val, snr_test, MODULATION_CLASSES_2018

def process_dataset_with_denoising_2018(file_path, denoising_method, batch_size, specific_snrs, max_samples_per_class_snr):
    """
    Process the 2018 dataset with denoising in batches to manage memory.
    """
    print(f"Processing dataset with {denoising_method} denoising...")

    # First pass: collect samples by (class, SNR) combination for balanced sampling
    class_snr_samples = {}
    total_processed = 0

    with h5py.File(file_path, 'r') as f:
        total_samples = f['X'].shape[0]

        for start_idx in range(0, total_samples, batch_size):
            end_idx = min(start_idx + batch_size, total_samples)

            X_batch = f['X'][start_idx:end_idx]
            y_batch = f['Y'][start_idx:end_idx]
            snr_batch = f['Z'][start_idx:end_idx].flatten()

            # Filter by specific SNRs if requested
            if specific_snrs is not None:
                mask = np.isin(snr_batch, specific_snrs)
                X_batch = X_batch[mask]
                y_batch = y_batch[mask]
                snr_batch = snr_batch[mask]

            # Group by (class, SNR) combination
            y_indices = np.argmax(y_batch, axis=1)
            for i in range(len(X_batch)):
                class_idx = y_indices[i]
                snr_val = snr_batch[i]
                key = (class_idx, snr_val)

                if key not in class_snr_samples:
                    class_snr_samples[key] = []

                # Limit samples per class-SNR combination if specified
                if max_samples_per_class_snr is None or len(class_snr_samples[key]) < max_samples_per_class_snr:
                    class_snr_samples[key].append({
                        'x': X_batch[i],
                        'y': y_batch[i],
                        'snr': snr_val
                    })
                elif len(class_snr_samples[key]) == max_samples_per_class_snr:
                    # Log when we hit the limit (only once per key)
                    print(f"📊 Reached limit of {max_samples_per_class_snr} samples for {MODULATION_CLASSES_2018[class_idx]} at {snr_val}dB")

            total_processed += len(X_batch)
            if total_processed % 50000 == 0:
                print(f"Processed {total_processed:,} samples...")

    print(f"Collected samples for {len(class_snr_samples)} (class, SNR) combinations")

    # Print statistics about collected samples
    total_collected = sum(len(samples) for samples in class_snr_samples.values())
    print(f"📊 Total samples collected: {total_collected:,}")
    if max_samples_per_class_snr is not None:
        expected_per_combination = min(max_samples_per_class_snr, total_collected // len(class_snr_samples))
        print(f"📊 Expected ~{expected_per_combination} samples per (class, SNR) combination")

    # Show some example counts
    print("📊 Sample counts for first 5 combinations:")
    for i, (key, samples) in enumerate(list(class_snr_samples.items())[:5]):
        class_idx, snr_val = key
        print(f"   {MODULATION_CLASSES_2018[class_idx]} at {snr_val}dB: {len(samples)} samples")

    # Second pass: apply denoising and collect all data
    X_all_list = []
    y_all_list = []
    snr_all_list = []

    total_denoised = 0
    for (class_idx, snr_val), samples in class_snr_samples.items():
        print(f"Denoising class {MODULATION_CLASSES_2018[class_idx]} at {snr_val}dB: {len(samples)} samples")

        for sample_data in samples:
            X_sample = sample_data['x']
            y_sample = sample_data['y']
            snr_sample = sample_data['snr']

            if denoising_method.lower() == 'gpr':
                # Apply GPR denoising
                i_component = X_sample[:, 0]
                q_component = X_sample[:, 1]
                complex_signal = i_component + 1j * q_component

                total_power = calculate_power(i_component, q_component)
                noise_std = estimate_noise_std(total_power, snr_sample)
                length_scale_val = 5.0 if snr_sample >= 0 else min(10, 5.0 - snr_sample * 0.25)

                denoised_signal = apply_gp_regression(complex_signal, noise_std, kernel_name='rbf', length_scale=length_scale_val)

                X_sample[:, 0] = np.real(denoised_signal)
                X_sample[:, 1] = np.imag(denoised_signal)

            elif denoising_method.lower() == 'efficient_gpr_per_sample':
                # For efficient GPR, we'd need to adapt the existing function
                # For now, skip denoising or implement as needed
                pass

            X_all_list.append(X_sample)
            y_all_list.append(y_sample)
            snr_all_list.append(snr_sample)

            total_denoised += 1
            if total_denoised % 1000 == 0:
                progress = total_denoised / sum(len(samples) for samples in class_snr_samples.values()) * 100
                print(f"Denoising progress: {total_denoised:,} samples ({progress:.1f}%)")

    X_all = np.array(X_all_list)
    y_all = np.array(y_all_list)
    snr_values_all = np.array(snr_all_list)

    print(f"Denoising complete. Final dataset shape: {X_all.shape}")

    return X_all, y_all, snr_values_all

def load_full_dataset_2018(file_path, batch_size, specific_snrs, max_samples_per_class_snr):
    """
    Load the full 2018 dataset without denoising, using batch processing.
    """
    print("Loading dataset without denoising...")

    class_snr_samples = {}
    total_processed = 0

    with h5py.File(file_path, 'r') as f:
        total_samples = f['X'].shape[0]

        for start_idx in range(0, total_samples, batch_size):
            end_idx = min(start_idx + batch_size, total_samples)

            X_batch = f['X'][start_idx:end_idx]
            y_batch = f['Y'][start_idx:end_idx]
            snr_batch = f['Z'][start_idx:end_idx].flatten()

            # Filter by specific SNRs if requested
            if specific_snrs is not None:
                mask = np.isin(snr_batch, specific_snrs)
                X_batch = X_batch[mask]
                y_batch = y_batch[mask]
                snr_batch = snr_batch[mask]

            # Group by (class, SNR) combination for balanced sampling
            y_indices = np.argmax(y_batch, axis=1)
            for i in range(len(X_batch)):
                class_idx = y_indices[i]
                snr_val = snr_batch[i]
                key = (class_idx, snr_val)

                if key not in class_snr_samples:
                    class_snr_samples[key] = []

                # Limit samples per class-SNR combination if specified
                if max_samples_per_class_snr is None or len(class_snr_samples[key]) < max_samples_per_class_snr:
                    class_snr_samples[key].append({
                        'x': X_batch[i],
                        'y': y_batch[i],
                        'snr': snr_val
                    })
                elif len(class_snr_samples[key]) == max_samples_per_class_snr:
                    # Log when we hit the limit (only once per key)
                    print(f"📊 Reached limit of {max_samples_per_class_snr} samples for {MODULATION_CLASSES_2018[class_idx]} at {snr_val}dB")

            total_processed += len(X_batch)
            if total_processed % 100000 == 0:
                print(f"Processed {total_processed:,} samples...")

    print(f"Collected samples for {len(class_snr_samples)} (class, SNR) combinations")

    # Collect all data
    X_all_list = []
    y_all_list = []
    snr_all_list = []

    for (class_idx, snr_val), samples in class_snr_samples.items():
        for sample_data in samples:
            X_all_list.append(sample_data['x'])
            y_all_list.append(sample_data['y'])
            snr_all_list.append(sample_data['snr'])

    X_all = np.array(X_all_list)
    y_all = np.array(y_all_list)
    snr_values_all = np.array(snr_all_list)

    print(f"Dataset loading complete. Final shape: {X_all.shape}")

    return X_all, y_all, snr_values_all

if __name__ == "__main__":
    # Test the preprocessing functions for 2018 dataset
    file_path = "../data/RML2018.01a/GOLD_XYZ_OSC.0001_1024.hdf5"

    try:
        # Test with a small subset for quick testing
        print("Testing prepare_data_by_snr_stratified_2018 with small dataset:")
        X_train, X_val, X_test, y_train, y_val, y_test, snr_train, snr_val, snr_test, mods = prepare_data_by_snr_stratified_2018(
            file_path,
            augment_data=False,
            denoising_method='none',
            batch_size=5000,
            max_samples_per_class_snr=100  # Small subset for testing
        )

        print(f"Test completed successfully!")
        print(f"Classes: {len(mods)}")
        print(f"Training: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")

    except FileNotFoundError:
        print(f"Error: Dataset file not found at {file_path}")
        print("Please ensure the path is correct.")
    except Exception as e:
        print(f"Error during testing: {e}")