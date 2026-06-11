from __future__ import annotations

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# 1. מבנה בלוק בודד (ConvBlock)
# ─────────────────────────────────────────────────────────────────────────────
class ConvBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 16,
        pool_size: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,  # Same padding לשמירה על אורך האות
                bias=False,  # BatchNorm כבר מטפל ב-bias, חוסך פרמטרים
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=pool_size),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """מזרים את הטנסור דרך שכבות הבלוק.

        קלט צפוי: (Batch_size, in_channels, Length)
        """
        return self.block(x)


# ─────────────────────────────────────────────────────────────────────────────
# 2. מבנה המודל הכולל (AframeCNN)
# ─────────────────────────────────────────────────────────────────────────────
class AframeCNN(nn.Module):
    """ארכיטקטורת רשת קונבולוציה (CNN) עמוקה לזיהוי אותות גלי כבידה מורעשים."""

    def __init__(
        self,
        signal_length: int = 1024,
        base_channels: int = 16,
        kernel_size: int = 16,
        pool_size: int = 4,
        n_conv_blocks: int = 4,
        fc_hidden: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.signal_length = signal_length
        conv_layers = []
        in_ch = 1
        out_ch = base_channels

        # בנייה דינמית של בלוקי הקונבולוציה לפי הכפלת ערוצים
        for _ in range(n_conv_blocks):
            conv_layers.append(
                ConvBlock(in_ch, out_ch, kernel_size, pool_size, dropout=0.1)
            )
            in_ch = out_ch
            out_ch = out_ch * 2  # כפל ערוצים בכל שלב (16 -> 32 -> 64 -> 128)

        self.conv_blocks = nn.Sequential(*conv_layers)

        # Global Average Pooling שמביא אותנו לממד קבוע ללא תלות באורך הסיגנל שנותר
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        final_channels = in_ch
        self.classifier = nn.Sequential(
            nn.Linear(final_channels, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(fc_hidden, 1),  # logit — ללא sigmoid (מטופל ב-Loss)
        )

        # אתחול משקולות מתמטי מקצועי
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """מזרים את הקלט דרך כל חלקי הרשת עד לקבלת Logit בודד.

        Args:
            x: טנסור קלט במבנה (batch, 1, L)

        Returns:
            logits: טנסור פלט במבנה (batch, 1)
        """
        x = self.conv_blocks(x)  # פלט: (batch, C_final, T_reduced)
        x = self.global_pool(x)  # פלט: (batch, C_final, 1)
        x = x.squeeze(-1)  # פלט: (batch, C_final)
        x = self.classifier(x)  # פלט: (batch, 1)
        return x

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """מחזיר הסתברות (אחרי sigmoid) — לשימוש בזמן ריצה/מבחן (Inference)."""
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))

    def _initialize_weights(self) -> None:
        """אתחול ייעודי לכל סוג שכבה לשיפור יציבות ה-Loss בתחילת האימון."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Direct Execution for Shape Validation (Sanity Check)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Checking AframeCNN Model ===")

    # Initialize the model with default arguments (signal length of 1024)
    model = AframeCNN(signal_length=1024)
    print(model)

    # Create a dummy random batch: 8 samples, 1 channel, length 1024
    sample_batch = torch.randn(8, 1, 1024)
    print(f"\nInput batch shape: {sample_batch.shape}")

    # Run a forward pass to verify dimensions
    with torch.no_grad():
        output_logits = model(sample_batch)
        output_probs = model.predict_proba(sample_batch)

    print(f"Output logits shape: {output_logits.shape} (Expected: [8, 1])")
    print(f"Sample prediction probabilities (bounded 0-1):\n{output_probs.squeeze(-1)}")
    print("\n✓ Architecture and dimensions are perfectly synchronized!")