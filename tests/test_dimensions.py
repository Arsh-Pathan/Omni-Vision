"""Unit tests for dimension loading and registry."""

import numpy as np
import pytest
from omnivision.dimensions.registry import DimensionRegistry

def test_dimension_registry_discovery():
    registry = DimensionRegistry()
    count = registry.discover()
    assert count > 0
    assert "original" in registry
    assert "cyberpunk" in registry

def test_dimension_process_frame():
    registry = DimensionRegistry()
    registry.discover()
    original_cls = registry.get("original")
    original_dim = original_cls.cls()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    output = original_dim.process(frame)
    assert output.shape == frame.shape
