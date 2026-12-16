import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class CloudflaredTokenTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.runtime = Path(self.temporary.name)
        memory = patch(
            "linux.cloudflared_token.runtime_is_memory_backed", return_value=True
        )
        memory.start()
        self.addCleanup(memory.stop)

    def test_materializes_keyring_token_in_private_runtime_file(self):
        from linux.cloudflared_token import materialize_token

        with patch("linux.cloudflared_token.read_token", return_value=b"test-token"):
            path = materialize_token(self.runtime)
        self.assertEqual(path.read_bytes(), b"test-token")
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)

    def test_missing_secret_does_not_replace_existing_runtime_token(self):
        from linux.cloudflared_token import materialize_token

        with patch("linux.cloudflared_token.read_token", return_value=b"old-token"):
            path = materialize_token(self.runtime)
        with patch("linux.cloudflared_token.read_token", side_effect=RuntimeError("locked")):
            with self.assertRaisesRegex(RuntimeError, "locked"):
                materialize_token(self.runtime)
        self.assertEqual(path.read_bytes(), b"old-token")

    def test_symlink_token_is_not_followed(self):
        from linux.cloudflared_token import materialize_token

        directory = self.runtime / "wildl-id"
        directory.mkdir(mode=0o700)
        victim = self.runtime / "victim"
        victim.write_bytes(b"untouched")
        (directory / "cloudflared-token").symlink_to(victim)
        with patch("linux.cloudflared_token.read_token", return_value=b"test-token"):
            with self.assertRaises(OSError):
                materialize_token(self.runtime)
        self.assertEqual(victim.read_bytes(), b"untouched")

    def test_refuses_runtime_directory_on_persistent_storage(self):
        from linux.cloudflared_token import materialize_token

        with (
            patch("linux.cloudflared_token.read_token", return_value=b"test-token"),
            patch("linux.cloudflared_token.runtime_is_memory_backed", return_value=False),
        ):
            with self.assertRaisesRegex(RuntimeError, "memory-backed"):
                materialize_token(self.runtime)
        self.assertFalse((self.runtime / "wildl-id").exists())

    def test_runtime_environment_points_to_token_file(self):
        from linux.cloudflared_token import tunnel_environment

        environment = tunnel_environment(self.runtime, {})
        self.assertEqual(
            environment["CLOUDFLARED_TOKEN_FILE"],
            str(self.runtime / "wildl-id/cloudflared-token"),
        )
        self.assertEqual(environment["HOST_UID"], str(os.getuid()))
        self.assertEqual(environment["HOST_GID"], str(os.getgid()))

    def test_locked_keyring_does_not_start_tunnel(self):
        from linux import cloudflared_token

        with (
            patch.dict(os.environ, {"XDG_RUNTIME_DIR": str(self.runtime)}),
            patch.object(cloudflared_token, "read_token", side_effect=RuntimeError("locked")),
            patch.object(cloudflared_token.subprocess, "run") as docker,
        ):
            self.assertEqual(cloudflared_token.main(), 1)
            docker.assert_not_called()

    def test_tunnel_start_does_not_reconfigure_visitor(self):
        from linux import cloudflared_token

        with (
            patch.dict(os.environ, {"XDG_RUNTIME_DIR": str(self.runtime)}),
            patch.object(cloudflared_token, "materialize_token"),
            patch.object(cloudflared_token.subprocess, "run") as docker,
        ):
            self.assertEqual(cloudflared_token.main(), 0)
        self.assertIn("--no-deps", docker.call_args.args[0])
        self.assertIn("--force-recreate", docker.call_args.args[0])
