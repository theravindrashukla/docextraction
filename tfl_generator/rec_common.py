"""Shared by the text recogniser: its character set, label clean-up, line cropping and the network itself."""
import unicodedata

import cv2
import numpy as np
import torch.nn as nn

CHARS = "".join(chr(c) for c in range(32, 127)) + "≤≥±×°•μ†‡§αβ"
INDEX = {c: i + 1 for i, c in enumerate(CHARS)}          # 0 is the CTC blank
HEIGHT = 32
MAX_WIDTH = 1280
SAME = str.maketrans({"−": "-", "–": "-", "—": "-", "‐": "-", "‑": "-", "’": "'", "‘": "'", "“": '"', "”": '"',
                      "∗": "*", "⩽": "≤", "⩾": "≥", "∙": "•", "·": "•"})


def clean(text):
    """The label as the recogniser is expected to write it, or None if it has characters outside the set."""
    text = " ".join(unicodedata.normalize("NFKC", text).translate(SAME).split())
    return text if text and all(c in INDEX for c in text) else None


def crop_quad(img, quad):
    """Cut a (slightly tilted) detected box out of an RGB array and level it, as the OCR engine does."""
    q = np.array(quad, np.float32)
    w = int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[2] - q[3])))
    h = int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])))
    if w < 2 or h < 2:
        return None
    m = cv2.getPerspectiveTransform(q, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    return cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)


def to_input(crop):
    """RGB or grey crop -> grey array of height 32, width kept in proportion (capped)."""
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    w = min(max(int(round(crop.shape[1] * HEIGHT / crop.shape[0])), 8), MAX_WIDTH)
    return cv2.resize(crop, (w, HEIGHT), interpolation=cv2.INTER_AREA if crop.shape[0] > HEIGHT else cv2.INTER_CUBIC)


def conv(a, b, pool=None):
    layers = [nn.Conv2d(a, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
    return layers + ([nn.MaxPool2d(pool, pool)] if pool else [])


class CRNN(nn.Module):
    """Convolutions, then a two-layer bidirectional LSTM, one output per 4 pixels of width (CTC)."""

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(*conv(1, 64, (2, 2)), *conv(64, 128, (2, 2)), *conv(128, 256), *conv(256, 256, (2, 1)),
                                 *conv(256, 384), *conv(384, 384, (2, 1)), *conv(384, 384, (2, 1)))
        self.rnn = nn.LSTM(384, 256, 2, bidirectional=True, batch_first=True)    # LSTM dropout fails to compile on ROCm
        self.out = nn.Linear(512, len(CHARS) + 1)

    def forward(self, x):                      # x: (batch, 1, 32, width)
        f = self.cnn(x).squeeze(2).permute(0, 2, 1)
        return self.out(self.rnn(f)[0])        # (batch, width / 4, classes)
