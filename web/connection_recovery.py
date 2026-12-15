"""Recover pages whose NiceGUI socket cannot reconnect on its own.

NiceGUI reloads the page only when a reconnect times out or its handshake
fails. Behind Cloudflare Access, an expired session makes socket.io requests
redirect cross-origin to the login page, which the browser reports as a plain
network error. socket.io then retries forever and the "Connection lost" popup
never clears, typically after a computer sleeps or iOS suspends the tab.

This script waits for a prolonged disconnect, then probes ``/health`` without
following redirects. A response or an Access redirect means a full page reload
can recover (or show the Access login); a network error or gateway failure
means the server is still unavailable, so socket.io keeps retrying.
"""

RECOVERY_DELAY_MS = 10_000
CHECK_INTERVAL_MS = 2_000

CONNECTION_RECOVERY_SCRIPT = f"""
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
      if (!window.socket.connected && (response.ok || response.type === "opaqueredirect")) {{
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
    button.textContent = "Reload page";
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

CONNECTION_RECOVERY_HEAD_HTML = f"""<style>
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
<script>{CONNECTION_RECOVERY_SCRIPT}</script>"""
