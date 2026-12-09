"""Triplet transient classifier: ResNet18 training and transfer learning."""

from . import training
from .training import NextTripletDataset, Sample

__version__ = "0.1.0"

__all__ = ["NextTripletDataset", "Sample", "training"]
