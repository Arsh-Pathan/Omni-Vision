"""Unit tests for configuration loading and validation."""

import pytest
from omnivision.config.settings import AppConfig, ConfigError, load_config

def test_default_config_loading():
    config = load_config()
    assert isinstance(config, AppConfig)
    assert config.camera.index == 0
    assert config.camera.target_fps > 0

def test_config_overrides():
    config = load_config(overrides={"camera": {"index": 2, "target_fps": 60}})
    assert config.camera.index == 2
    assert config.camera.target_fps == 60

def test_invalid_camera_index():
    with pytest.raises(ConfigError):
        load_config(overrides={"camera": {"index": -1}})
