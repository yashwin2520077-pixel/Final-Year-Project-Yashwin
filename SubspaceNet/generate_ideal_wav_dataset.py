"""
Generate a clean, ideal-ULA WAV-derived dataset for the
SNR-Adaptive Deep Augmented Root-MUSIC project.

IMPORTANT:
- This script does NOT modify main.py.
- It does NOT touch data/weights.
- It creates a completely separate dataset:
    data/datasets/ideal_wav_clean/
- The dataset format matches the current custom train_adaptive.py:
    sample[0] = SubspaceNet autocorrelation tensor [tau, 2N, N]
    sample[1] = DOA target [M] in radians
    sample[2] = SNR in dB
    sample[3] = target alpha

The two WAV files are treated as two independent source waveforms.
An ideal 8-element ULA is then synthesized mathematically.

No:
- gain mismatch
- phase mismatch
- element-position perturbation
- mutual coupling
- steering-vector error
- array calibration error

SNRs:
    -10, -5, +5, +10 dB

Train/test data are generated independently so the test set is not
simply copied from the training set.
"""

import math
import random
from pathlib import Path


import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly, hilbert


# ================================================================
# CONFIGURATION
# ================================================================

ROOT = Path.cwd()

WAV_1 = ROOT / "data" / "speech" / "LJ001-0152.wav"
WAV_2 = ROOT / "data" / "speech" / "LJ001-0169.wav"

OUTPUT_ROOT = ROOT / "data" / "datasets" / "ideal_wav_clean"

SNR_LIST = [-10.0, -5.0, 5.0, 10.0]

# Keep this aligned with the existing project.
N = 8
M = 2
T = 1150
TAU = 8

# 25k train + 2.5k test for EACH SNR = 110k samples total.
# Change these only if generation time/RAM becomes an issue.
TRAIN_SAMPLES_PER_SNR = 25000
TEST_SAMPLES_PER_SNR = 2500

# DOA generation.
DOA_MIN = -60.0
DOA_MAX = 60.0
MIN_DOA_SEPARATION = 15.0

# Ideal half-wavelength ULA.
D_OVER_LAMBDA = 0.5

# Reproducibility.
SEED = 20260925

# Target alpha settings MUST match train_adaptive.py / models.py.
ALPHA_MAX = 0.85
SNR_CENTER = -5.0
SNR_SCALE = 5.0

# Process samples in chunks to avoid excessive temporary RAM.
CHUNK_SIZE = 512

# Audio augmentation.
# The waveform is converted to a complex analytic signal.
USE_HILBERT = True

# Small random source-level gain augmentation prevents the network from
# memorizing the absolute waveform energy of the two recordings.
SOURCE_GAIN_DB = 3.0


# ================================================================
# REPRODUCIBILITY
# ================================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ================================================================
# ALPHA TARGET
# ================================================================

def target_alpha_from_snr(snr_db):
    """
    Same mapping used by the current adaptive training pipeline:
    low SNR -> low alpha -> stronger denoising
    high SNR -> high alpha -> lighter denoising
    """
    return ALPHA_MAX * (
        1.0
        / (
            1.0
            + math.exp(-(snr_db - SNR_CENTER) / SNR_SCALE)
        )
    )


# ================================================================
# AUDIO LOADING
# ================================================================

def load_wav(path):
    if not path.exists():
        raise FileNotFoundError("WAV file not found: " + str(path))

    fs, audio = wavfile.read(str(path))

    audio = np.asarray(audio)

    # Stereo -> mono.
    if audio.ndim == 2:
        audio = np.mean(audio.astype(np.float64), axis=1)
    else:
        audio = audio.astype(np.float64)

    # Remove DC.
    audio = audio - np.mean(audio)

    # Normalize to [-1, 1] approximately.
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    return int(fs), audio


def resample_audio(audio, old_fs, new_fs):
    if old_fs == new_fs:
        return audio

    g = math.gcd(old_fs, new_fs)
    up = new_fs // g
    down = old_fs // g

    return resample_poly(audio, up, down)


def prepare_source(audio):
    """
    Convert the real speech waveform into a complex analytic waveform.
    This gives each source a physically useful complex baseband-like
    representation for the synthetic narrowband array model.
    """
    if USE_HILBERT:
        source = hilbert(audio)
    else:
        source = audio.astype(np.complex128)

    source = source.astype(np.complex64)

    # Remove residual DC.
    source = source - np.mean(source)

    rms = np.sqrt(np.mean(np.abs(source) ** 2))

    if rms < 1e-10:
        raise RuntimeError("Source waveform has almost zero energy.")

    source = source / rms

    return source


# ================================================================
# DOA GENERATION
# ================================================================

def generate_doa():
    while True:
        doa = np.sort(
            np.random.uniform(
                DOA_MIN,
                DOA_MAX,
                size=M
            )
        )

        if np.min(np.diff(doa)) >= MIN_DOA_SEPARATION:
            return doa


# ================================================================
# IDEAL ULA STEERING MATRIX
# ================================================================

def steering_matrix(doa_deg):
    """
    Ideal ULA:
        N = 8
        d/lambda = 0.5

    No array errors are introduced anywhere in this function.
    """
    doa_rad = np.deg2rad(doa_deg)

    element_index = np.arange(N, dtype=np.float32)

    phase = (
        2.0
        * np.pi
        * D_OVER_LAMBDA
        * element_index[:, None]
        * np.sin(doa_rad)[None, :]
    )

    return np.exp(-1j * phase).astype(np.complex64)


# ================================================================
# AUDIO SEGMENT
# ================================================================

def random_audio_segment(source):
    """
    Randomly crop exactly T samples.

    If the source is shorter than T, circularly repeat it.
    """
    if len(source) < T:
        repeats = int(np.ceil(T / len(source))) + 1
        source = np.tile(source, repeats)

    start = np.random.randint(0, len(source) - T + 1)
    segment = source[start:start + T].copy()

    # Remove segment mean.
    segment = segment - np.mean(segment)

    rms = np.sqrt(np.mean(np.abs(segment) ** 2))

    if rms < 1e-8:
        return random_audio_segment(source)

    segment = segment / rms

    # Independent source-level gain augmentation.
    gain_db = np.random.uniform(
        -SOURCE_GAIN_DB,
        SOURCE_GAIN_DB
    )

    segment *= 10.0 ** (gain_db / 20.0)

    return segment.astype(np.complex64)


# ================================================================
# AUTOCORRELATION TENSOR
# ================================================================

def create_autocorrelation_tensor_batch(X):
    """
    Batch-compatible version of the original SubspaceNet
    data_handler.autocorrelation_matrix() implementation.

    Input:
        X: [B, N, T] complex

    Output:
        [B, TAU, 2N, N] float32
    """

    X = torch.from_numpy(X)

    batch_tensors = []

    for b in range(X.shape[0]):

        X_sample = X[b]

        lag_tensors = []

        for lag in range(TAU):

            Rx_lag = torch.zeros(
                X_sample.shape[0],
                X_sample.shape[0],
                dtype=torch.complex128
            )

            for t in range(X_sample.shape[1] - lag):

                x1 = torch.unsqueeze(
                    X_sample[:, t],
                    1
                )

                x2 = torch.t(
                    torch.unsqueeze(
                        torch.conj(X_sample[:, t + lag]),
                        1
                    )
                )

                Rx_lag += torch.matmul(
                    x1 - torch.mean(X_sample),
                    x2 - torch.mean(X_sample)
                )

            Rx_lag = Rx_lag / (
                X_sample.shape[-1] - lag
            )

            Rx_lag = torch.cat(
                (
                    torch.real(Rx_lag),
                    torch.imag(Rx_lag)
                ),
                0
            )

            lag_tensors.append(
                Rx_lag.float()
            )

        batch_tensors.append(
            torch.stack(lag_tensors, dim=0)
        )

    return torch.stack(batch_tensors, dim=0)

# ================================================================
# ONE SYNTHETIC ARRAY BATCH
# ================================================================

def generate_batch(source_1, source_2, snr_db, batch_size):
    X_batch = np.empty(
        (batch_size, N, T),
        dtype=np.complex64
    )

    doa_batch = np.empty(
        (batch_size, M),
        dtype=np.float32
    )

    steering_cache = {}

    for b in range(batch_size):

        doa = generate_doa()
        doa_batch[b] = doa

        # Source waveforms.
        s1 = random_audio_segment(source_1)
        s2 = random_audio_segment(source_2)

        S = np.stack(
            (s1, s2),
            axis=0
        )

        # Ideal steering matrix.
        key = tuple(np.round(doa, 5))

        if key not in steering_cache:
            steering_cache[key] = steering_matrix(doa)

        A = steering_cache[key]

        # Noise-free array observation.
        X_clean = A @ S

        # Normalize total received signal power.
        signal_power = np.mean(
            np.abs(X_clean) ** 2
        )

        # Correct amplitude relation:
        # SNR = 10 log10(Psignal / Pnoise)
        noise_power = signal_power / (
            10.0 ** (snr_db / 10.0)
        )

        noise = (
            np.sqrt(noise_power / 2.0)
            * (
                np.random.randn(N, T)
                + 1j * np.random.randn(N, T)
            )
        )

        X_batch[b] = (
            X_clean + noise
        ).astype(np.complex64)

    return X_batch, doa_batch


# ================================================================
# DATASET WRITER
# ================================================================

def generate_dataset_for_snr(
    source_1,
    source_2,
    snr_db,
    number_of_samples,
    output_dir,
    phase,
):
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    alpha = target_alpha_from_snr(snr_db)

    dataset = []

    remaining = number_of_samples

    print("")
    print(
        "Generating "
        + phase
        + " SNR="
        + str(snr_db)
        + " dB"
    )
    print(
        "Samples: "
        + str(number_of_samples)
        + " | alpha target: "
        + str(round(alpha, 4))
    )

    while remaining > 0:

        current = min(
            CHUNK_SIZE,
            remaining
        )

        X, doa = generate_batch(
            source_1,
            source_2,
            snr_db,
            current
        )

        X_model = create_autocorrelation_tensor_batch(X)

        for i in range(current):

            doa_rad = torch.tensor(
                np.deg2rad(doa[i]),
                dtype=torch.float64
            )

            snr_tensor = torch.tensor(
                snr_db,
                dtype=torch.float32
            )

            alpha_tensor = torch.tensor(
                alpha,
                dtype=torch.float32
            )

            dataset.append(
                (
                    X_model[i],
                    doa_rad,
                    snr_tensor,
                    alpha_tensor
                )
            )

        remaining -= current

        print(
            "  generated "
            + str(number_of_samples - remaining)
            + " / "
            + str(number_of_samples)
        )

        del X
        del X_model

    filename = (
        "SubspaceNet_DataSet_"
        + "NarrowBand_"
        + "non-coherent_"
        + str(number_of_samples)
        + "_M=2_N=8_T=200_SNR="
        + str(snr_db)
        + "_eta=0_sv_noise_var0_bias=0.0.h5"
    )

    destination = output_dir / filename

    torch.save(
        dataset,
        destination
    )

    print(
        "Saved: "
        + str(destination)
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 70)
    print(" CLEAN IDEAL ULA WAV DATASET GENERATOR")
    print("=" * 70)

    print("")
    print("Source 1: " + str(WAV_1))
    print("Source 2: " + str(WAV_2))
    print("")
    print("Array: 8-element ideal ULA")
    print("Sources: 2")
    print("Snapshots: 1150")
    print("Tau: 8")
    print("SNRs: " + str(SNR_LIST))
    print("DOA range: " + str(DOA_MIN) + " to " + str(DOA_MAX) + " deg")
    print("Minimum DOA separation: " + str(MIN_DOA_SEPARATION) + " deg")
    print("")
    print("NO array calibration errors.")
    print("NO gain mismatch.")
    print("NO phase mismatch.")
    print("NO position perturbation.")
    print("NO mutual coupling.")
    print("")

    fs1, audio1 = load_wav(WAV_1)
    fs2, audio2 = load_wav(WAV_2)

    # Use a common sampling rate.
    target_fs = max(fs1, fs2)

    audio1 = resample_audio(
        audio1,
        fs1,
        target_fs
    )

    audio2 = resample_audio(
        audio2,
        fs2,
        target_fs
    )

    source_1 = prepare_source(audio1)
    source_2 = prepare_source(audio2)

    print(
        "Common audio sampling rate: "
        + str(target_fs)
        + " Hz"
    )

    print(
        "Source 1 samples: "
        + str(len(source_1))
    )

    print(
        "Source 2 samples: "
        + str(len(source_2))
    )

    train_dir = OUTPUT_ROOT / "train"
    test_dir = OUTPUT_ROOT / "test"

    train_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    test_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("")
    print("Output:")
    print("  " + str(train_dir))
    print("  " + str(test_dir))

    for snr in SNR_LIST:

        generate_dataset_for_snr(
            source_1,
            source_2,
            snr,
            TRAIN_SAMPLES_PER_SNR,
            train_dir,
            "train"
        )

        generate_dataset_for_snr(
            source_1,
            source_2,
            snr,
            TEST_SAMPLES_PER_SNR,
            test_dir,
            "test"
        )

    print("")
    print("=" * 70)
    print("DATASET GENERATION COMPLETE")
    print("=" * 70)
    print("")
    print("Dataset location:")
    print(str(OUTPUT_ROOT))
    print("")
    print("Nothing was written to data/weights.")
    print("")


if __name__ == "__main__":
    main()
