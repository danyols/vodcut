from __future__ import annotations

import os
from importlib.machinery import ModuleSpec
from pathlib import Path

import pytest

from vodcut import gpu_runtime


def fake_nvidia_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "nvidia"
    (root / "cublas" / "bin").mkdir(parents=True)
    (root / "cudnn" / "bin").mkdir(parents=True)
    (root / "stray").mkdir()
    (root / "stray" / "bin").write_text("a file named bin, not a directory")
    spec = ModuleSpec("nvidia", loader=None, is_package=True)
    spec.submodule_search_locations = [str(root)]
    monkeypatch.setattr("vodcut.gpu_runtime.importlib.util.find_spec", lambda name: spec)
    return root


def test_dll_dirs_empty_when_nvidia_package_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vodcut.gpu_runtime.importlib.util.find_spec", lambda name: None)
    assert gpu_runtime.nvidia_dll_dirs() == []


def test_dll_dirs_empty_when_find_spec_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(name: str) -> None:
        raise ValueError("nvidia.__spec__ is None")

    monkeypatch.setattr("vodcut.gpu_runtime.importlib.util.find_spec", boom)
    assert gpu_runtime.nvidia_dll_dirs() == []


def test_dll_dirs_finds_bin_directories_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = fake_nvidia_package(tmp_path, monkeypatch)
    assert gpu_runtime.nvidia_dll_dirs() == [root / "cublas" / "bin", root / "cudnn" / "bin"]


def test_register_is_a_noop_off_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_nvidia_package(tmp_path, monkeypatch)
    monkeypatch.setattr("vodcut.gpu_runtime.sys.platform", "linux")
    monkeypatch.setenv("PATH", "/usr/bin")
    assert gpu_runtime.register_nvidia_dll_dirs() == []
    assert os.environ["PATH"] == "/usr/bin"


def test_register_prepends_once_and_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = fake_nvidia_package(tmp_path, monkeypatch)
    added: list[str] = []
    monkeypatch.setattr("vodcut.gpu_runtime.sys.platform", "win32")
    monkeypatch.setattr("vodcut.gpu_runtime.os.add_dll_directory", added.append, raising=False)
    monkeypatch.setenv("PATH", os.pathsep.join(["C:\\existing"]))

    gpu_runtime.register_nvidia_dll_dirs()
    gpu_runtime.register_nvidia_dll_dirs()

    entries = os.environ["PATH"].split(os.pathsep)
    assert entries.count(str(root / "cublas" / "bin")) == 1
    assert entries.count(str(root / "cudnn" / "bin")) == 1
    assert entries[-1] == "C:\\existing"  # ours go in front, the user's PATH is kept
    assert str(root / "cublas" / "bin") in added


def test_register_does_not_add_an_empty_path_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty PATH entry means "current directory": a DLL-hijacking risk."""
    fake_nvidia_package(tmp_path, monkeypatch)
    monkeypatch.setattr("vodcut.gpu_runtime.sys.platform", "win32")
    monkeypatch.setattr("vodcut.gpu_runtime.os.add_dll_directory", lambda d: None, raising=False)
    monkeypatch.setenv("PATH", "")
    gpu_runtime.register_nvidia_dll_dirs()
    assert "" not in os.environ["PATH"].split(os.pathsep)


def test_register_survives_a_directory_that_cannot_be_added(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = fake_nvidia_package(tmp_path, monkeypatch)

    def flaky(directory: str) -> None:
        if "cublas" in directory:
            raise OSError("directory vanished")

    monkeypatch.setattr("vodcut.gpu_runtime.sys.platform", "win32")
    monkeypatch.setattr("vodcut.gpu_runtime.os.add_dll_directory", flaky, raising=False)
    monkeypatch.setenv("PATH", "C:\\existing")
    assert gpu_runtime.register_nvidia_dll_dirs() == [root / "cudnn" / "bin"]
