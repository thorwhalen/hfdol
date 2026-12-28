#!/usr/bin/env python3
"""deploy_webapp.py — push a webapp to a HuggingFace Space.

Full cycle: (optional) npm build → stage → upload → factory reboot → wait.

The work is done by `hfdol.deploy`. This script is a CLI wrapper for ad-hoc
terminal use.

USAGE:
    python deploy_webapp.py --space OWNER/NAME --repo /path/to/repo --package PKG
    python deploy_webapp.py --space OWNER/NAME --repo . --package PKG --pin '~=0.2.0'
    python deploy_webapp.py --space OWNER/NAME --repo . --package PKG --skip-build --no-restart

Assumes the standard layout:
    REPO/webapp/api/         FastAPI source (gets COPYed into the image)
    REPO/webapp/ui/          React + Vite (dist/ is what gets shipped)
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
from ipaddress import ip_address
from urllib.parse import urlsplit

from hfdol.deploy import (
    DFLT_IGNORE_PATTERNS,
    _resolve_token,
    deploy_webapp,
    render_pypi_webapp_dockerfile,
    render_space_readme,
    stage_webapp,
)


_FROM_ORIGIN = object()  # "take the source from the origin remote"


def source_url(repo_dir: pathlib.Path) -> str | None:
    """The web address of the repo's ``origin`` remote, without credentials; None if none."""
    try:
        remote = subprocess.run(
            ["git", "-C", str(repo_dir), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    scheme = "https"
    scp = re.match(r"^[\w.-]+@([^:/@\[\]]+):(.+)$", remote)  # git@host:owner/repo
    if scp:
        host, path = scp.groups()
        host = host.rstrip(".")
        over_ssh = True
    else:
        try:
            parts = urlsplit(remote)
            port = parts.port
        except ValueError:  # a malformed address or port
            return None
        given = parts.scheme.lower()
        if given not in ("http", "https", "ssh", "git") or not parts.hostname:
            return None
        host = (parts.hostname or "").rstrip(".")  # no user, password or token
        if not _public_host(host):
            return None  # a private machine's name stays off the public page
        over_ssh = given in ("ssh", "git")
        if not over_ssh:
            if ":" in host:
                host = f"[{host}]"
            if port and port != {"http": 80, "https": 443}[given]:
                host, scheme = f"{host}:{port}", given
        path = parts.path[1:] if over_ssh else parts.path  # ssh://host/owner/repo
    if over_ssh and not _public_forge(host, path):
        return None  # a private machine's name and paths stay off the public page
    path = path.split("?")[0].split("#")[0].strip().strip("/")
    segments = (segment.split(";")[0] for segment in path.split("/"))
    path = "/".join(segment for segment in segments if segment)
    path = path[: -len(".git")] if path.lower().endswith(".git") else path
    return f"{scheme}://{host}/{path}" if path else None


_PRIVATE_SUFFIXES = (
    ".local",
    ".lan",
    ".internal",
    ".home.arpa",
    ".localhost",
    ".corp",
    ".home",
    ".intranet",
    ".private",
    ".localdomain",
    ".ts.net",
    ".test",
    ".example",
    ".invalid",
)


def _plain_host(host: str) -> str:
    """``host`` lower-cased, without brackets, with every kind of dot read as a dot, and
    without a trailing one."""
    for dot in "\u3002\uff0e\uff61":
        host = host.replace(dot, ".")
    return host.lower().strip("[]").rstrip(".")


def _public_host(host: str) -> bool:
    """Whether ``host`` is a domain name, not an address, a bare name or a local suffix."""
    host = _plain_host(host)
    if ":" in host:
        return False  # an IPv6 address, in any form
    try:
        ip_address(host)
        return False
    except ValueError:
        pass
    last_label = host.rsplit(".", 1)[-1]
    if last_label.isdigit() or last_label.startswith("0x"):
        return False  # a short or hex form of an address (127.1, 0x7f.0.0.1)
    return "." in host and not host.endswith(_PRIVATE_SUFFIXES)


def _public_forge(host: str, path: str) -> bool:
    """Whether an ssh remote looks like a hosted forge (a domain, an ``owner/repo``
    path) rather than a machine of one's own (a bare name, an address, a full path)."""
    return _public_host(host) and not path.startswith(("/", "~"))


def upload_ignore_patterns(patterns, readme: str, api, space: str) -> tuple:
    """``patterns``, plus ``README.md`` for ``readme="keep"`` when the Space has one."""
    patterns = tuple(patterns)
    if readme == "keep" and api.file_exists(space, "README.md", repo_type="space"):
        return (*patterns, "README.md")
    return patterns


def space_readme_body(
    title: str,
    *,
    repo_dir: pathlib.Path,
    package: str,
    source: str | None | object = _FROM_ORIGIN,
) -> str:
    """The Space page: the title, the source repo, the package.

    ``source`` is the address to show; by default the one of the repo's ``origin`` remote
    (when it has a public one); ``None`` leaves the line out.
    """
    lines = [f"# {title}", ""]
    if source is _FROM_ORIGIN:
        source = source_url(repo_dir)
    if source:
        lines.append(f"- Source: {source}")
    lines.append(f"- Package: https://pypi.org/project/{package}/")
    return "\n".join(lines) + "\n"


def _hf_api():
    from huggingface_hub import HfApi

    return HfApi(token=_resolve_token(None))


def build_ui(repo_dir: pathlib.Path) -> None:
    ui_dir = repo_dir / "webapp" / "ui"
    if not ui_dir.is_dir():
        sys.exit(f"webapp/ui/ not found in {repo_dir}")
    print(f"Building UI in {ui_dir} ...")
    subprocess.run(["npm", "run", "build"], cwd=ui_dir, check=True)
    print("UI build complete.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--space", required=True, help='HF Space repo, e.g. "thorwhalen/typola".'
    )
    ap.add_argument("--repo", required=True, help="Local source repo directory.")
    ap.add_argument(
        "--package",
        required=True,
        help="PyPI package name to install in the Dockerfile.",
    )
    ap.add_argument("--extras", default="web", help='PyPI extras (default: "web").')
    ap.add_argument(
        "--pin", default="~=0.1.0", help='PyPI version spec (default: "~=0.1.0").'
    )
    ap.add_argument(
        "--title",
        default=None,
        help="Space display title (defaults to package name capitalised).",
    )
    ap.add_argument(
        "--staging", default=None, help="Staging dir (default: /tmp/{package}-space)."
    )
    ap.add_argument("--message", default="Update webapp source", help="Commit message.")
    ap.add_argument(
        "--skip-build", action="store_true", help="Don't run npm; reuse existing dist/."
    )
    ap.add_argument(
        "--no-restart", action="store_true", help="Upload only; don't factory reboot."
    )
    ap.add_argument(
        "--no-wait", action="store_true", help="Don't wait for the build to settle."
    )
    ap.add_argument(
        "--timeout", type=int, default=900, help="Seconds to wait for build."
    )
    ap.add_argument(
        "--cache",
        action="append",
        default=[],
        help="A 'pre-cache' shell command to RUN in the Dockerfile (repeatable).",
    )
    source_group = ap.add_mutually_exclusive_group()
    source_group.add_argument(
        "--source",
        default=None,
        help="Source address for the README (default: the origin remote's).",
    )
    source_group.add_argument(
        "--no-source", action="store_true", help="Leave the source line out."
    )
    ap.add_argument(
        "--readme",
        choices=["write", "keep"],
        default="write",
        help="'keep' leaves a README the Space already has as it is (default: write).",
    )
    args = ap.parse_args()
    if args.source is not None and not args.source.strip():
        ap.error("--source needs an address (or use --no-source)")

    repo_dir = pathlib.Path(args.repo).expanduser().resolve()
    staging_dir = pathlib.Path(
        args.staging or f"/tmp/{args.package}-space"
    ).expanduser()
    title = args.title or args.package.capitalize()

    if not args.skip_build:
        build_ui(repo_dir)

    stage_webapp(
        staging_dir=staging_dir,
        api_src=repo_dir / "webapp" / "api",
        ui_dist_src=repo_dir / "webapp" / "ui" / "dist",
        dockerfile_text=render_pypi_webapp_dockerfile(
            package=args.package,
            extras=args.extras,
            version_spec=args.pin,
            extra_run_lines=args.cache,
        ),
        readme_text=render_space_readme(
            title=title,
            body=space_readme_body(
                title,
                repo_dir=repo_dir,
                package=args.package,
                source=None
                if args.no_source
                else (args.source.strip() if args.source else _FROM_ORIGIN),
            ),
        ),
    )

    result = deploy_webapp(
        repo_id=args.space,
        source_dir=staging_dir,
        message=args.message,
        ignore_patterns=upload_ignore_patterns(
            DFLT_IGNORE_PATTERNS,
            args.readme,
            _hf_api() if args.readme == "keep" else None,
            args.space,
        ),
        rebuild=not args.no_restart,
        wait=not args.no_wait,
        timeout=args.timeout,
    )

    if result is not None and not result.succeeded:
        sys.exit(1)


if __name__ == "__main__":
    main()
