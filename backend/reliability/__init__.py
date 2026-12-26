"""Phase 4 Hallucination Detection, Contradiction, Uncertainty, Abstention, and Verification."""

from backend.reliability.abstention import ABSTENTION_MESSAGE, AbstentionPolicy
from backend.reliability.contradiction import Contradiction, ContradictionDetector
from backend.reliability.hallucination import (
    FaithfulnessReport,
    FaithfulnessVerifier,
    HeuristicFaithfulnessVerifier,
)
from backend.reliability.uncertainty import UncertaintyAssessment, UncertaintyEstimator
from backend.reliability.verification import VerificationLoop, VerificationResult

__all__ = [
    "ABSTENTION_MESSAGE",
    "AbstentionPolicy",
    "Contradiction",
    "ContradictionDetector",
    "FaithfulnessReport",
    "FaithfulnessVerifier",
    "HeuristicFaithfulnessVerifier",
    "UncertaintyAssessment",
    "UncertaintyEstimator",
    "VerificationLoop",
    "VerificationResult",
]
