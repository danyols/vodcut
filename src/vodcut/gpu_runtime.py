"""Make the pip-installed NVIDIA runtime libraries loadable on Windows.

CTranslate2 (the engine under faster-whisper) loads cuBLAS and cuDNN lazily, by DLL name,
the first time it runs on the GPU. The ``nvidia-*-cu12`` wheels put those DLLs in
``site-packages/nvidia/<lib>/bin``, which is not on the Windows DLL search path, so without
help the load fails with "Could not load library cudnn_ops64_9.dll".

Call ``register_nvidia_dll_dirs()`` once, before the first GPU inference.

Windows only. On Linux the equivalent is ``LD_LIBRARY_PATH``, which must be set before the
process starts, so it cannot be fixed from inside Python; the project does not install the
wheels there (see pyproject.toml).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def nvidia_dll_dirs() -> list[Path]:
    """Directories inside the ``nvidia`` namespace package that contain DLLs."""
    try:
        spec = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError):
        return []
    if spec is None or spec.submodule_search_locations is None:
        return []
    dirs: list[Path] = []
    for root in spec.submodule_search_locations:
        dirs.extend(sorted(p for p in Path(root).glob("*/bin") if p.is_dir()))
    return dirs


def register_nvidia_dll_dirs() -> list[Path]:
    """Add the NVIDIA wheel DLL directories to the search path. Returns those added.

    No-op off Windows. Safe to call more than once.
    """
    if sys.platform != "win32":
        return []
    # Drop empty PATH entries: an empty entry means "the current directory", which is a
    # classic way to get a DLL loaded from somewhere it should not be.
    entries = [entry for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
    present = {os.path.normcase(entry) for entry in entries}  # Windows paths ignore case
    registered: list[Path] = []
    for directory in nvidia_dll_dirs():
        try:
            # Both mechanisms: add_dll_directory covers LoadLibraryEx with the safe-search
            # flags, PATH covers a plain LoadLibrary by name. Which one a native library
            # uses is its own choice, and getting it wrong only shows up at inference time.
            os.add_dll_directory(str(directory))
        except OSError:
            continue  # directory vanished or is unreadable; the others may still work
        registered.append(directory)
        if os.path.normcase(str(directory)) not in present:
            entries.insert(0, str(directory))
            present.add(os.path.normcase(str(directory)))
    os.environ["PATH"] = os.pathsep.join(entries)
    return registered
