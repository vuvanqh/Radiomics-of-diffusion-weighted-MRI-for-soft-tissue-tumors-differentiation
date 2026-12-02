"""Data containers shared across the package: plain dataclasses with no processing logic."""

from habitat_analysis.data_models.cross_validation import CrossValidationSplits, Fold
from habitat_analysis.data_models.fitted_models import GaussianMixtureFit, KMeansFit, MultiOtsuFit
from habitat_analysis.data_models.patient_case import PatientCase
from habitat_analysis.data_models.resampling import ResampledPatient, ResamplingSettings
from habitat_analysis.data_models.split_result import AssignmentSet, SplitResult, SplitStatus

__all__ = [
    "AssignmentSet",
    "CrossValidationSplits",
    "Fold",
    "GaussianMixtureFit",
    "KMeansFit",
    "MultiOtsuFit",
    "PatientCase",
    "ResampledPatient",
    "ResamplingSettings",
    "SplitResult",
    "SplitStatus",
]
