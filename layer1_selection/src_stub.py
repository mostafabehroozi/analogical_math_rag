"""Test helper: the duplicate guard's text features, imported from the repository's src package."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.duplicate_guard import text_features as feats  # noqa: E402,F401
