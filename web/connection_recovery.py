"""Recover pages whose NiceGUI socket cannot reconnect on its own.

NiceGUI reloads the page only when a reconnect times out or its handshake
fails. Behind Cloudflare Access, an expired session makes socket.io requests
redirect cross-origin to the login page, which the browser reports as a plain
network error. socket.io then retries forever and the "Connection lost" popup
never clears, typically after a computer sleeps or iOS suspends the tab.

This script waits for a prolonged disconnect, then probes ``/health`` without
following redirects. An Access redirect triggers a reload to show the login;
otherwise socket.io keeps retrying without an unnecessary page reload.
"""

import json

from src import i18n

RECOVERY_DELAY_MS = 10_000
CHECK_INTERVAL_MS = 2_000

_CONNECTION_RECOVERY_SCRIPT = f"""
(() => {{
  const RECOVERY_DELAY_MS = {RECOVERY_DELAY_MS};
  let disconnectedSince = null;
  let probing = false;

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
      if (!window.socket.connected && response.type === "opaqueredirect") {{
        window.location.reload();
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
