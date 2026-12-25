"""Loaded by pytest before the tests: lets them import the modules in logic/pipeline/."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
