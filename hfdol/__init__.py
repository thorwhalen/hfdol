"""Huggingface interface.

Names are imported on first use, so ``import hfdol.viewer`` (standard library only)
does not pay for ``datasets`` and ``huggingface_hub``.
"""

_LAZY = {
    "datasets": "hfdol.base",
    "models": "hfdol.base",
    "spaces": "hfdol.base",
    "papers": "hfdol.base",
    "HfMapping": "hfdol.base",
    "get_size": "hfdol.base",
    "deploy_webapp": "hfdol.deploy",
    "create_or_update_space": "hfdol.deploy",
    "upload_app_dir": "hfdol.deploy",
    "factory_reboot": "hfdol.deploy",
    "wait_for_build": "hfdol.deploy",
    "ensure_write_token": "hfdol.deploy",
    "render_pypi_webapp_dockerfile": "hfdol.deploy",
    "render_space_readme": "hfdol.deploy",
    "stage_webapp": "hfdol.deploy",
}

__all__ = [*_LAZY, "viewer"]


def __getattr__(name):
    import importlib

    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    if name == "viewer":
        return importlib.import_module("hfdol.viewer")
    raise AttributeError(f"module 'hfdol' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
