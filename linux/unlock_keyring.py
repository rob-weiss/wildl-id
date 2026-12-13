"""Unlock the login keyring using an encrypted Secret Service session."""

import getpass
import sys
import warnings

COLLECTION = "/org/freedesktop/secrets/collection/login"
ENCRYPTED_SESSION = "dh-ietf1024-sha256-aes128-cbc-pkcs7"


def unlock(service, bus, secret, gio, glib, read_password=getpass.getpass):
    def locked():
        return bus.call_sync(
            "org.freedesktop.secrets", COLLECTION,
            "org.freedesktop.DBus.Properties", "Get",
            glib.Variant("(ss)", ("org.freedesktop.Secret.Collection", "Locked")),
            None, gio.DBusCallFlags.NONE, 15000, None,
        ).unpack()[0]

    if not locked():
        return
    if service.get_session_algorithms() != ENCRYPTED_SESSION:
        raise RuntimeError("Refusing to unlock through an unencrypted or unknown session.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        password = read_password("Keyring passphrase: ").rstrip("\r\n")
    if not password:
        raise RuntimeError("Keyring passphrase must not be empty.")
    encoded = service.encode_dbus_secret(
        secret.Value.new(password, len(password.encode("utf-8")), "text/plain")
    )
    bus.call_sync(
        "org.freedesktop.secrets", "/org/freedesktop/secrets",
        "org.gnome.keyring.InternalUnsupportedGuiltRiddenInterface",
        "UnlockWithMasterPassword",
        glib.Variant.new_tuple(glib.Variant("o", COLLECTION), encoded),
        None, gio.DBusCallFlags.NONE, 15000, None,
    )
    if locked():
        raise RuntimeError("Login keyring remains locked.")


def main():
    try:
        import gi
        gi.require_version("Secret", "1")
        from gi.repository import Gio, GLib, Secret
    except (ImportError, ValueError):
        print("Install python3-gi and gir1.2-secret-1 to unlock the keyring.", file=sys.stderr)
        return 1

    try:
        service = Secret.Service.get_sync(Secret.ServiceFlags.OPEN_SESSION, None)
        bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        unlock(service, bus, Secret, Gio, GLib)
    except (GLib.Error, RuntimeError, OSError, getpass.GetPassWarning, EOFError) as error:
        print(f"Keyring unlock failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
