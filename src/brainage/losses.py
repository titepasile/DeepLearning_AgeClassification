"""Loss for the two-headed network (grading point 5).

Output, activation and loss per task:

| Task             | Output   | Activation              | Loss           |
| Age (regression) | 1 neuron | none (linear)           | L1 (= MAE)     |
| Sex (2 classes)  | 1 neuron | sigmoid, inside the loss | BCEWithLogits |

* L1 instead of MSE: MSE squares the error, so one error of 4 years counts 16 times
  as much as an error of 1 year, and a few unusual subjects would pull the whole
  model. L1 also optimises the reported metric (MAE) directly.
* Logits, not probabilities, go into the loss: BCEWithLogitsLoss applies the
  sigmoid internally in a numerically stable way.
* Age is standardised (see dataset.AgeScaler), so both loss terms have a similar size
  at the start; ``sex_weight`` balances them.
"""

from __future__ import annotations

import torch
from torch import nn


class AgeSexLoss(nn.Module):
    """total = L1(age, scaled) + sex_weight * BCEWithLogits(sex)."""

    def __init__(self, sex_weight: float = 0.5) -> None:
        super().__init__()
        self.sex_weight = sex_weight
        self.age_loss = nn.L1Loss()
        self.sex_loss = nn.BCEWithLogitsLoss()

    def forward(
        self, age_pred: torch.Tensor, sex_logit: torch.Tensor, age_target: torch.Tensor, sex_target: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        age = self.age_loss(age_pred, age_target)
        sex = self.sex_loss(sex_logit, sex_target)
        return {"total": age + self.sex_weight * sex, "age": age, "sex": sex}
