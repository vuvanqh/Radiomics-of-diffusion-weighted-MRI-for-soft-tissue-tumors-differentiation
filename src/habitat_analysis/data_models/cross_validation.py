"""Cross-validation folds as loaded from cv_splits.json (see data_contract.py for validation)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    fold: int
    train: tuple[str, ...]
    test: tuple[str, ...]


@dataclass(frozen=True)
class CrossValidationSplits:
    n_folds: int
    seed: int | None
    folds: tuple[Fold, ...]

    def test_fold_of(self, patient_id: str) -> int:
        for fold in self.folds:
            if patient_id in fold.test:
                return fold.fold
        raise KeyError(f"{patient_id} is not in any test fold")
