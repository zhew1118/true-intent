"""
True Intent - AI Agent Verification for Digital Advertising
"""

from .detectors import BaseDetector, PatternDetector
from .models import EnsembleClassifier

__version__ = "0.1.0"
__all__ = ["BaseDetector", "PatternDetector", "EnsembleClassifier"]