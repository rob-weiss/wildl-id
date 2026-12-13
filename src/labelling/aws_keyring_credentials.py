"""AWS credential_process backed by Linux Secret Service."""

import json
import subprocess
import sys


def read_secret(account):
    try:
        result = subprocess.run(
            ["secret-tool", "lookup", "service", "wildl-id-aws", "account", account],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except FileNotFoundError as error:
        raise RuntimeError("secret-tool is not installed") from error
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(
            f"Secret Service item {account} is unavailable or the keyring is locked"
        ) from error
    value = result.stdout.rstrip("\r\n")
    if not value or "\n" in value or "\r" in value:
        raise RuntimeError(f"Secret Service item {account} is empty or invalid")
    return value


def main():
    try:
        access_key = read_secret("access-key-id")
        secret_key = read_secret("secret-access-key")
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps({
        "Version": 1,
        "AccessKeyId": access_key,
        "SecretAccessKey": secret_key,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
