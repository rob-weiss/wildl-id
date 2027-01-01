"""Recover pages whose NiceGUI socket cannot reconnect on its own.

NiceGUI reloads the page only when a reconnect times out or its handshake
fails. Behind Cloudflare Access, an expired session makes socket.io requests
redirect cross-origin to the login page, which the browser reports as a plain
network error. socket.io then retries forever and the "Connection lost" popup
never clears, typically after a computer sleeps or iOS suspends the tab.

This script waits for a prolonged disconnect, then probes ``/health`` without
following redirects. An Access redirect, or a healthy server that the socket
still cannot reach, triggers a reload so the user does not have to click
"Reload page". At most one automatic reload runs per tab every two minutes, so
a socket blocked by a proxy cannot cause a reload loop; after that the manual
button remains.
"""

import json

from src import i18n

RECOVERY_DELAY_MS = 10_000
CHECK_INTERVAL_MS = 2_000
AUTO_RELOAD_WINDOW_MS = 120_000

_CONNECTION_RECOVERY_SCRIPT = f"""
(() => {{
  const RECOVERY_DELAY_MS = {RECOVERY_DELAY_MS};
  const AUTO_RELOAD_WINDOW_MS = {AUTO_RELOAD_WINDOW_MS};
  const AUTO_RELOAD_KEY = "wildlAutoReloadAt";
  let disconnectedSince = null;
  let probing = false;

  function autoReloadAllowed() {{
    const last = Number(sessionStorage.getItem(AUTO_RELOAD_KEY) || 0);
    return last === 0 || Date.now() - last > AUTO_RELOAD_WINDOW_MS;
  }}

  function reloadAutomatically() {{
    sessionStorage.setItem(AUTO_RELOAD_KEY, String(Date.now()));
    window.location.reload();
  }}

  async function check() {{
    const socket = window.socket;
    if (!socket || socket.connected) {{
      disconnectedSince = null;
      return;
    }}
    disconnectedSince ??= Date.now();
    if (probing || document.visibilityState === "hidden") return;
    if (Date.now() - disconnectedSince < RECOVERY_DELAY_MS) return;
    probing = true;
    try {{
      const response = await fetch("/health", {{
        cache: "no-store",
        credentials: "same-origin",
        redirect: "manual",
      }});
      const accessRedirect = response.type === "opaqueredirect";
      // A healthy server with a dead socket will not recover by itself; reload now.
      if (!window.socket.connected && (accessRedirect || response.ok) && autoReloadAllowed()) {{
        reloadAutomatically();
      }}
    }} catch {{
      // The server or network is unavailable; socket.io keeps retrying.
    }} finally {{
      probing = false;
    }}
  }}

  function addReloadButton() {{
    const popup = document.getElementById("popup");
    if (!popup) return;
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = window.wildlReloadPageLabel;
    button.className = "connection-reload-button";
    button.addEventListener("click", () => window.location.reload());
    popup.appendChild(button);
  }}

  if (document.readyState === "loading") {{
    document.addEventListener("DOMContentLoaded", addReloadButton);
  }} else {{
    addReloadButton();
  }}
  setInterval(check, {CHECK_INTERVAL_MS});
  document.addEventListener("visibilitychange", check);
  window.addEventListener("pageshow", check);
  window.addEventListener("online", check);
}})();
"""


def connection_recovery_script(language: str = i18n.DEFAULT_LANGUAGE) -> str:
    label = i18n.default_catalogue().translate(language, "connection.reload")
    encoded = json.dumps(label).replace("<", "\\u003c")
    return f"window.wildlReloadPageLabel = {encoded};\n{_CONNECTION_RECOVERY_SCRIPT}"


CONNECTION_RECOVERY_SCRIPT = connection_recovery_script()


def connection_recovery_head_html(language: str = i18n.DEFAULT_LANGUAGE) -> str:
    return f"""<style>
.connection-reload-button {{
    align-self: flex-start;
    border: 1px solid #214a3a;
    border-radius: 6px;
    background: #214a3a;
    color: white;
    cursor: pointer;
    font: inherit;
    padding: 0.35em 0.9em;
    pointer-events: auto;
}}
</style>
<script>{connection_recovery_script(language)}</script>"""


CONNECTION_RECOVERY_HEAD_HTML = connection_recovery_head_html()
