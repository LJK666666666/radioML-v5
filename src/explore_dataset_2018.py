import h5py
import numpy as np
import matplotlib.pyplot as plt
import os
import datetime
import json

# RML2018.01a modulation classes (fixed order)
MODULATION_CLASSES = [
    "OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK",
    "16APSK", "32APSK", "64APSK", "128APSK", "16QAM", "32QAM", "64QAM",
    "128QAM", "256QAM", "AM-SSB-WC", "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC",
    "FM", "GMSK", "OQPSK"
]

def load_radioml_2018_metadata(file_path):
    """
    Load metadata from RML2018.01a dataset without loading the full dataset.
    Returns information about the dataset structure.
    """
    print(f"Loading dataset metadata from {file_path}...")
    try:
        with h5py.File(file_path, 'r') as f:
            total_samples = f['X'].shape[0]
            signal_length = f['X'].shape[1]
            num_channels = f['X'].shape[2]

            # Get unique SNR values
            snrs = np.unique(f['Z'][:])
            num_classes = f['Y'].shape[1]

            print("Dataset metadata loaded successfully!")
            print(f"Total samples: {total_samples:,}")
            print(f"Signal length: {signal_length}")
            print(f"Channels: {num_channels} (I/Q)")
            print(f"Number of modulation classes: {num_classes}")
            print(f"SNR range: {snrs[0]}dB to {snrs[-1]}dB")

            return {
                'total_samples': total_samples,
                'signal_length': signal_length,
                'num_channels': num_channels,
                'num_classes': num_classes,
                'snrs': snrs.tolist(),
                'modulation_classes': MODULATION_CLASSES
            }
    except Exception as e:
        print(f"Error loading dataset metadata: {e}")
        return None

def load_radioml_2018_batch(file_path, start_idx=0, batch_size=1000):
    """
    Load a batch of data from RML2018.01a dataset.
    This allows processing large datasets without loading everything into memory.

    Args:
        file_path: Path to the HDF5 file
        start_idx: Starting index for the batch
        batch_size: Number of samples to load

    Returns:
        X_batch: Signal data (batch_size, 1024, 2)
        y_batch: One-hot encoded labels (batch_size, 24)
        snr_batch: SNR values (batch_size,)
    """
    try:
        with h5py.File(file_path, 'r') as f:
            end_idx = min(start_idx + batch_size, f['X'].shape[0])

            X_batch = f['X'][start_idx:end_idx]
            Y_batch = f['Y'][start_idx:end_idx]
            Z_batch = f['Z'][start_idx:end_idx].flatten()

            return X_batch, Y_batch, Z_batch
    except Exception as e:
        print(f"Error loading batch: {e}")
        return None, None, None

def explore_dataset_2018(file_path, sample_size=10000):
    """
    Explore the RML2018.01a dataset by sampling data.

    Args:
        file_path: Path to the HDF5 file
        sample_size: Number of samples to analyze (to avoid memory issues)
    """
    print(f"\nExploring RML2018.01a dataset...")

    # First get metadata
    metadata = load_radioml_2018_metadata(file_path)
    if metadata is None:
        return None, None

    print(f"\nAnalyzing sample of {sample_size:,} examples...")

    # Load a sample of data for analysis
    with h5py.File(file_path, 'r') as f:
        total_samples = f['X'].shape[0]

        # Sample indices randomly to get representative data
        np.random.seed(42)
        sample_indices = np.random.choice(total_samples, min(sample_size, total_samples), replace=False)
        sample_indices = np.sort(sample_indices)  # Sort for h5py compatibility  # Sort for h5py compatibility

        # Load sampled data
        Y_sample = f['Y'][sample_indices]
        Z_sample = f['Z'][sample_indices].flatten()

    # Convert one-hot to class indices
    y_classes = np.argmax(Y_sample, axis=1)
    snrs = np.unique(Z_sample)

    print(f"\nSNR values in dataset:")
    print(snrs)

    print(f"\nModulation types:")
    for i, mod in enumerate(MODULATION_CLASSES):
        print(f"{i:2d}: {mod}")

    # Count examples per modulation type in sample
    print(f"\nExamples per modulation type (in sample of {len(sample_indices):,}):")
    unique_classes, counts = np.unique(y_classes, return_counts=True)
    for class_idx, count in zip(unique_classes, counts):
        print(f"{MODULATION_CLASSES[class_idx]:>12}: {count:>6} examples")

    # Count examples per SNR in sample
    print(f"\nExamples per SNR (in sample of {len(sample_indices):,}):")
    unique_snrs, snr_counts = np.unique(Z_sample, return_counts=True)
    for snr, count in zip(unique_snrs, snr_counts):
        print(f"{snr:>3}dB: {count:>6} examples")

    return MODULATION_CLASSES, snrs

def plot_signal_examples_2018(file_path, mods, snrs, output_dir=None, show_plots=True, num_examples=12):
    """
    Plot examples of different modulation types from RML2018.01a dataset.

    Args:
        file_path: Path to the HDF5 file
        mods: List of modulation types
        snrs: List of SNR values
        output_dir: Directory to save figures
        show_plots: Whether to display plots
        num_examples: Number of modulation examples to plot
    """
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    # Get timestamp for unique filenames
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # Choose a good SNR for visualization (middle range)
    target_snr = 18 if 18 in snrs else snrs[len(snrs)//2]
    print(f"Using SNR {target_snr}dB for visualization")

    # Load sample data to find examples of each modulation at target SNR
    sample_data = {}
    with h5py.File(file_path, 'r') as f:
        # Sample a larger chunk to ensure we get examples of each modulation
        sample_size = 50000
        total_samples = f['X'].shape[0]

        np.random.seed(42)
        sample_indices = np.random.choice(total_samples, min(sample_size, total_samples), replace=False)
        sample_indices = np.sort(sample_indices)  # Sort for h5py compatibility

        X_sample = f['X'][sample_indices]
        Y_sample = f['Y'][sample_indices]
        Z_sample = f['Z'][sample_indices].flatten()

        # Find first example of each modulation type at target SNR
        y_classes = np.argmax(Y_sample, axis=1)

        for class_idx in range(min(num_examples, len(mods))):
            # Find samples with this class and target SNR
            mask = (y_classes == class_idx) & (Z_sample == target_snr)
            if np.any(mask):
                indices = np.where(mask)[0]
                sample_data[class_idx] = X_sample[indices[0]]  # Take first example

    # Plot time domain signals
    plt.figure(figsize=(15, 10))

    plot_count = 0
    for class_idx, signal in sample_data.items():
        if plot_count >= num_examples:
            break

        i_component = signal[:, 0]  # I component
        q_component = signal[:, 1]  # Q component

        plt.subplot(4, 3, plot_count + 1)
        plt.plot(i_component[:256], label='I', alpha=0.8)  # Plot first 256 samples for clarity
        plt.plot(q_component[:256], label='Q', alpha=0.8)
        plt.title(f"{mods[class_idx]} at {target_snr}dB")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plot_count += 1

    plt.tight_layout()

    if output_dir:
        filename = f"modulation_examples_2018_{timestamp}.png"
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Saved time domain plot to: {filepath}")

    if show_plots:
        plt.show()
    else:
        plt.close()

    # Create IQ constellation plots
    plt.figure(figsize=(15, 10))

    plot_count = 0
    for class_idx, signal in sample_data.items():
        if plot_count >= num_examples:
            break

        i_component = signal[:, 0]  # I component
        q_component = signal[:, 1]  # Q component

        plt.subplot(4, 3, plot_count + 1)
        plt.scatter(i_component, q_component, s=1, alpha=0.6)
        plt.title(f"{mods[class_idx]} Constellation")
        plt.xlabel('I')
        plt.ylabel('Q')
        plt.grid(True, alpha=0.3)

        plot_count += 1

    plt.tight_layout()

    if output_dir:
        filename = f"constellations_2018_{timestamp}.png"
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Saved constellation plot to: {filepath}")

    if show_plots:
        plt.show()
    else:
        plt.close()

if __name__ == "__main__":
    # Output directory
    output_dir = "../output_2018/exploration"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Path to the RML2018.01a dataset
    dataset_path = "../data/RML2018.01a/GOLD_XYZ_OSC.0001_1024.hdf5"

    # Explore the dataset
    mods, snrs = explore_dataset_2018(dataset_path, sample_size=20000)

    if mods and snrs is not None:
        # Plot examples of each modulation type
        plot_signal_examples_2018(dataset_path, mods, snrs, output_dir, show_plots=True)

        # Save metadata
        metadata = load_radioml_2018_metadata(dataset_path)
        if metadata:
            metadata_path = os.path.join(output_dir, "dataset_metadata_2018.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"Saved dataset metadata to: {metadata_path}")