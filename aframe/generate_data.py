import os
from typing import Callable, Optional
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split


"""
window= הגודל מתוך הדגימה שאנחנו בודקים באותו רגע
sample_rate=קצב דגימה

נשים לב כי 
T = length / sample_rate
כלומר בנתונים ששמנו פה T=0.5[sec]


f_start:  תדירות התחלתית של הגל
f_end: תדירות סופית של הגל
נשים לב שהתדירות של הגל גדלה (כיאה לסוג זה של גל כבידה)

amplitude: אמפליטודה

np.ndarray: מערך חד-ממדי המכיל את האות הנוצר
"""
import numpy as np


def generate_chirp(
    window: int = 1024,
    sample_rate: float = 4096.0,
    f_start: float = 20.0,
    f_end: float = 300.0,
    amplitude: float = 3.0,
) -> np.ndarray:
    T = window / sample_rate

    # יוצר לנו לאורך השעון את הרגעים שבהם יש דגימה (ציר הזמן)
    t = np.linspace(0, T, window, endpoint=False)
    # חישוב הפאזה הרגעית עבור תדר שעולה ליניארית בזמן
    phase = 2 * np.pi * (f_start * t + 0.5 * (f_end - f_start) / T * t**2)
    # מעטפת אמפליטודה שגדלה עם הזמן (מדמה את התקרבות הגופים לפני המיזוג)
    envelope = 1 + 3 * (t / T) ** 2
    # בניית האות הסופי
    waveform = amplitude * envelope * np.sin(phase)

    return waveform



"""
מייצר רעש גאוסיאני 
length - האורך
noise_std - סטיית תקן של הרעש
"""
def generate_noise(
    length: int = 1024, 
    noise_std: float = 1.0
) -> np.ndarray:
    return np.random.normal(0.0, noise_std, size=length)



#הכנת דגימה "טובה
def make_signal_sample(
    length: int = 1024,
    sample_rate: float = 4096.0,
    snr: float = 1.5,
    noise_std: float = 1.0,
) -> np.ndarray:
    noise = generate_noise(length, noise_std)
    chirp = generate_chirp(length, sample_rate)

    #  התאמת עוצמת הגל ל-SNR המבוקש (פותר את הבעיה הפיזיקלית)
    chirp_normalized = chirp / (np.std(chirp) + 1e-8) * noise_std * snr
    signal = noise + chirp_normalized

    # נרמול סופי לממוצע 0 וסטיית תקן 1 (פותר את בעיית הרמאות של המודל)
    signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)

    return signal.astype(np.float32)

#הכנת דגימה "רעה
def make_noise_sample(length: int = 1024, noise_std: float = 1.0) -> np.ndarray:
    noise = generate_noise(length, noise_std)
    noise = (noise - np.mean(noise)) / (np.std(noise) + 1e-8)
    return noise.astype(np.float32)

#הכנת הרבה דגימות
def create_dataset(
    n_samples: int = 2000,
    length: int = 1024,
    sample_rate: float = 4096.0,
    snr: float = 1.5,
    noise_std: float = 1.0,
    pos_fraction: float = 0.5,
    inject_position: str = "random",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    np.random.seed(seed)
    n_positive = int(n_samples * pos_fraction)
    n_negative = n_samples - n_positive

    positives = np.array([
        make_signal_sample(length, sample_rate, snr, noise_std, inject_position)
        for _ in range(n_positive)
    ])

    negatives = np.array([
        make_noise_sample(length, noise_std)
        for _ in range(n_negative)
    ])
    X = np.concatenate([positives, negatives], axis=0)
    y = np.concatenate([np.ones(n_positive), np.zeros(n_negative)], axis=0).astype(np.float32)

    # ערבב
    idx = np.random.permutation(n_samples)
    return X[idx], y[idx]

#עד כאן הסימולציה, מכאן זה שמירות ובדיקות












# ─────────────────────────────────────────────────────────────────────────────
# 2. שמירה וטעינה מהדיסק
# ─────────────────────────────────────────────────────────────────────────────


def save_dataset(
    X: np.ndarray, y: np.ndarray, path: str = "data/raw_dataset.npz"
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, X=X, y=y)
    print(f"[generate_data] נשמר ל: {path}  |  X={X.shape}, y={y.shape}")


def load_dataset(path: str = "data/raw_dataset.npz") -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["X"], data["y"]


# ─────────────────────────────────────────────────────────────────────────────
# 3. מחלקת PyTorch Dataset וצינור הזרמת הנתונים (הקוד שהתווסף)
# ─────────────────────────────────────────────────────────────────────────────


class GravitationalWaveDataset(Dataset):
    """מחלקת Dataset שמכינה את הנתונים לפורמט של Conv1d ב-PyTorch."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        transform: Optional[Callable] = None,
    ) -> None:
        assert len(X) == len(y), "X ו-y חייבים להיות באותו גודל"
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx].copy()

        # המרה ל-Tensor והוספת ממד ערוץ (1, Length) עבור קונבולוציה חד-ממדית
        x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
        y_tensor = torch.tensor(self.y[idx], dtype=torch.float32)

        if self.transform is not None:
            x_tensor = self.transform(x_tensor)

        return x_tensor, y_tensor


def build_dataloaders(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 32,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """מחלק את המטריצות ל-Train, Val, Test ובונה DataLoaders."""
    full_ds = GravitationalWaveDataset(X, y)

    n_total = len(full_ds)
    n_train = int(n_total * train_frac)
    n_val = int(n_total * val_frac)
    n_test = n_total - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(
        full_ds, [n_train, n_val, n_test], generator=generator
    )

    print(f"[dataset] חלוקה: train={n_train}, val={n_val}, test={n_test}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, pin_memory=True
    )

    return train_loader, val_loader, test_loader


def get_loaders(
    data_path: str = "data/raw_dataset.npz",
    n_samples: int = 2000,
    length: int = 1024,
    sample_rate: float = 4096.0,
    snr: float = 1.5,
    noise_std: float = 1.0,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """הפונקציה הראשית שקובץ האימון יקרא לה.

    טוענת מהדיסק, ואם אין קובץ - מייצרת אותו אוטומטית.
    """
    if os.path.exists(data_path):
        print(f"[dataset] טוען קובץ קיים מ: {data_path}")
        X, y = load_dataset(data_path)
    else:
        print(f"[dataset] מייצר נתונים חדשים ({n_samples} דגימות)...")
        X, y = create_dataset(
            n_samples=n_samples,
            length=length,
            sample_rate=sample_rate,
            snr=snr,
            noise_std=noise_std,
            seed=seed,
        )
        save_dataset(X, y, data_path)

    return build_dataloaders(X, y, batch_size=batch_size, seed=seed)


# ─────────────────────────────────────────────────────────────────────────────
# 4. ויזואליזציה והרצה ישירה לבדיקה
# ─────────────────────────────────────────────────────────────────────────────


def plot_examples(
    n_samples: int = 2000,
    batch_size: int = 32,
    seed: int = 42,
    length: int = 1024,
    sample_rate: float = 4096.0,
    snr: float = 1.5,
    noise_std: float = 1.0,
) -> None:
    t = np.linspace(0, length / sample_rate, length) * 1000  # מילישניות

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(" Aframe Dataset", fontsize=14)

    chirp = generate_chirp(length, sample_rate)
    axes[0].plot(t, chirp, color="steelblue", lw=0.8)
    axes[0].set_title("Chirp Signal (clean)")
    axes[0].set_ylabel("Amplitude")

    sig_sample = make_signal_sample(length, sample_rate, snr, noise_std)
    axes[1].plot(t, sig_sample, color="darkorange", lw=0.6)
    axes[1].set_title(f"Signal + Noise  (SNR={snr})")
    axes[1].set_ylabel("Amplitude")

    noise_sample = make_noise_sample(length, noise_std)
    axes[2].plot(t, noise_sample, color="gray", lw=0.6)
    axes[2].set_title("Noise Only")
    axes[2].set_ylabel("Amplitude")
    axes[2].set_xlabel("time [ms]")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("=== generate_data.py ===")
    plot_examples()
    n_samples = 2000,
    seed = 42,
    length= 1024,
    sample_rate = 4096.0,
    snr = 1.5,
    noise_std = 1.0,

    X, y =create_dataset(
            n_samples=n_samples,
            length=length,
            sample_rate=sample_rate,
            snr=snr,
            noise_std=noise_std,
            seed=seed,
        )
    print(f"X shape: {X.shape}  |  y distribution: {y.mean():.2f} positive")
    save_dataset(X, y)