from __future__ import annotations

import sys
import types
from typing import Any
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from spatialdata.__main__ import cli, peek


def _patch_spatialdata_read(monkeypatch: pytest.MonkeyPatch, target: Any) -> None:
    try:
        import spatialdata as sd

        monkeypatch.setattr(sd.SpatialData, "read", target)
    except (ImportError, AttributeError):
        mock_sd = types.ModuleType("spatialdata")
        mock_sd.__path__ = ["src/spatialdata"]
        mock_sd.SpatialData = MagicMock()
        mock_sd.SpatialData.read = target
        monkeypatch.setitem(sys.modules, "spatialdata", mock_sd)


def test_peek_help() -> None:
    runner = CliRunner()
    result = runner.invoke(peek, ["--help"])
    assert result.exit_code == 0
    assert "Usage: peek [OPTIONS] PATH [images|labels|points|shapes|table]..." in result.output
    assert "Peek inside the SpatialData .zarr dataset" in result.output
    # PATH should be displayed as required, not optional [PATH]
    assert "[PATH]" not in result.output


def test_peek_missing_path() -> None:
    runner = CliRunner()
    result = runner.invoke(peek, [])
    assert result.exit_code == 2
    assert "Missing argument 'PATH'." in result.output


def test_peek_success(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_sdata = MagicMock()
    mock_sdata.__str__.return_value = "SpatialData object with 2 elements"
    mock_read = MagicMock(return_value=mock_sdata)

    _patch_spatialdata_read(monkeypatch, mock_read)

    runner = CliRunner()
    result = runner.invoke(peek, ["my_store.zarr", "images", "table"])
    assert result.exit_code == 0
    assert "SpatialData object with 2 elements" in result.output
    mock_read.assert_called_once_with("my_store.zarr", selection=("images", "table"))


def test_peek_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def mock_read(path: str, selection: tuple[str, ...]) -> None:
        raise ValueError("No group found in store")

    _patch_spatialdata_read(monkeypatch, mock_read)

    runner = CliRunner()
    result = runner.invoke(peek, ["empty.zarr"])
    assert result.exit_code == 1
    assert "Error: No group found in store" in result.output
    assert ".zarr storage not found at empty.zarr" in result.output


def test_peek_file_not_found_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def mock_read(path: str, selection: tuple[str, ...]) -> None:
        raise FileNotFoundError("missing.zarr does not exist")

    _patch_spatialdata_read(monkeypatch, mock_read)

    runner = CliRunner()
    result = runner.invoke(peek, ["missing.zarr"])
    assert result.exit_code == 1
    assert "Error: missing.zarr does not exist" in result.output
    assert ".zarr storage not found at missing.zarr" in result.output


def test_cli_group_peek(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_sdata = MagicMock()
    mock_sdata.__str__.return_value = "SpatialData object via CLI"
    mock_read = MagicMock(return_value=mock_sdata)

    _patch_spatialdata_read(monkeypatch, mock_read)

    runner = CliRunner()
    result = runner.invoke(cli, ["peek", "my_store.zarr"])
    assert result.exit_code == 0
    assert "SpatialData object via CLI" in result.output
