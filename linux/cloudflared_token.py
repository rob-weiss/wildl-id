"""Supply the Cloudflare tunnel token from Secret Service."""

import fcntl
import os
import re
import stat
import subprocess
import sys
from pathlib import Path


def read_token():
    try:
        result = subprocess.run(
            ["secret-tool", "lookup", "service", "wildl-id-cloudflare", "account", "tunnel-token"],
            check=True,
            capture_output=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("Cloudflare token is missing or Secret Service is locked") from error
    token = result.stdout.rstrip(b"\r\n")
    if not re.fullmatch(rb"[A-Za-z0-9_+=/.-]{1,8192}", token):
        raise RuntimeError("Cloudflare token from Secret Service is invalid")
    return token


def token_path(runtime):
    return Path(runtime) / "wildl-id" / "cloudflared-token"


def runtime_is_memory_backed(runtime):
    result = subprocess.run(
        ["findmnt", "--noheadings", "--output", "FSTYPE", "--target", str(runtime)],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )
    return result.stdout.strip() == "tmpfs"


def materialize_token(runtime):
    token = read_token()
    runtime = Path(runtime)
    runtime_info = runtime.stat()
    if runtime_info.st_uid != os.getuid() or stat.S_IMODE(runtime_info.st_mode) & 0o077:
        raise RuntimeError("Runtime directory must be private and owned by the current user")
    if not runtime_is_memory_backed(runtime):
        raise RuntimeError("Runtime directory must be memory-backed tmpfs")
    path = token_path(runtime)
    path.parent.mkdir(mode=0o700, exist_ok=True)
    directory = path.parent.lstat()
    if not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.getuid() or directory.st_mode & 0o077:
        raise RuntimeError("Tunnel runtime directory must be private and owned by the current user")
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "r+b") as output:
        fcntl.flock(output, fcntl.LOCK_EX)
        info = os.fstat(output.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise RuntimeError("Tunnel runtime token must be an owned regular file")
        os.fchmod(output.fileno(), 0o600)
        if output.read() != token:
            output.seek(0)
            output.truncate()
            output.write(token)
            output.flush()
    return path


def tunnel_environment(runtime, environment):
    environment = environment.copy()
    environment["HOST_UID"] = str(os.getuid())
    environment["HOST_GID"] = str(os.getgid())
    environment["CLOUDFLARED_TOKEN_FILE"] = str(token_path(runtime))
    return environment


def main():
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime:
        print("Cloudflare tunnel: XDG_RUNTIME_DIR is not set", file=sys.stderr)
        return 1
    try:
        materialize_token(runtime)
        subprocess.run(
            [
                "docker", "compose", "--profile", "tunnel", "up", "-d",
                "--no-deps", "--force-recreate", "tunnel",
            ],
            cwd=Path(__file__).resolve().parents[1],
            env=tunnel_environment(runtime, os.environ),
            check=True,
        )
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        print(f"Cloudflare tunnel startup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
