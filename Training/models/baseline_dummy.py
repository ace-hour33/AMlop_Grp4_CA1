"""
Baseline (PBI #47)
A model that ranks orders at random, which every model should beat.

DummyClassifier(strategy="prior") gives every order the training fraud rate (probability).

Log to MLFlow: python -m Training.train baseline_dummy
"""

from sklearn.dummy import DummyClassifier
from Training.train import Version

VERSIONS = [
    Version(
        model="dummy",
        classifier=DummyClassifier(strategy="prior"),
        notes="Dummy classifier predicting training class priors",
        preprocess=False, # ignore features
    ),
]
