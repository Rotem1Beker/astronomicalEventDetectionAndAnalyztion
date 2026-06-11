from __future__ import annotations

import os
import argparse

import numpy as np
import torch
from utils.config    import SIGNAL_LENGTH, SAMPLE_RATE, THRESHOLD, STRIDE, CHECKPOINT, SEED
from utils.plotting  import plot_signal, plot_detections
from cnn_model import AframeCNN
from generate_data import make_signal_sample, make_noise_sample, generate_chirp

"""
בדיקת אות אחד והחזרת הסתברות
single
"""

"""
streaming
"""