from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from generate_data import create_dataset
from generate_data import get_loaders
from cnn_model     import AframeCNN
from training.loss       import get_criterion, compute_metrics

DEFAULTS = dict(
    n_samples     = 4000,
    signal_length = 1024,
    snr           = 1.5,
    noise_std     = 1.0,
    batch_size    = 32,
    epochs        = 20,
    lr            = 1e-3,
    weight_decay  = 1e-4,
    pos_weight    = 1.0,
    loss_type     = "weighted_bce",
    save_path     = "checkpoints/best_model.pt",
    data_path     = "raw_dataset.npz",
    seed          = 42,
)

"""
epoch יחיד אימון
1. אימון המודל
2. לולאת batches (מעבר על נתונים)
3. forward pass וחישוב loss
4.backward pass ועדכון משקלים
5. איסוף נתונים לסטטיסטיקה ומציאת loss ממוצע
6. סיכום והחזרת תוצאות
"""

"""
epoch יחיד validation / evaluation הערכה\ולידציה
לבחון באופן אובייקטיבי אם המודל השתפר
כדי למנוע התאמת יתר
"""

"""
אימון המודל
"""
