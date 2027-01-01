"""Show a thin bar at the top of the page while the next page loads.

The server renders each page before the browser can show it, so a click can
leave the current page unchanged for several seconds. The bar appears as soon
as a navigation starts and hides again if the browser restores the page from
its back/forward cache.
"""

import json

from src import i18n

HIDE_AFTER_MS = 60_000

_PAGE_LOADING_SCRIPT = f"""
(() => {{
  const HIDE_AFTER_MS = {HIDE_AFTER_MS};
  let hideTimer = null;

  function bar() {{
    return document.getElementById("page-loading-bar");
  }}

  function show() {{
    const element = bar();
    if (!element) return;
    element.classList.add("active");
    clearTimeout(hideTimer);
    // A navigation that never happens, such as a download link, must not leave the bar running.
    hideTimer = setTimeout(hide, HIDE_AFTER_MS);
  }}

  function hide() {{
    const element = bar();
    if (!element) return;
    element.classList.remove("active");
    clearTimeout(hideTimer);
  }}

  function isPlainLinkClick(event) {{
    if (event.defaultPrevented || event.button !== 0) return false;
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return false;
    const link = event.target instanceof Element ? event.target.closest("a[href]") : null;
    if (!link || link.hasAttribute("download")) return false;
    if (link.target && link.target !== "_self") return false;
    return !link.getAttribute("href").startsWith("#");
  }}

  function create() {{
    if (bar()) return;
    const element = document.createElement("div");
    element.id = "page-loading-bar";
    element.setAttribute("role", "progressbar");
    element.setAttribute("aria-label", window.wildlPageLoadingLabel);
    element.appendChild(document.createElement("span"));
    document.body.appendChild(element);
  }}

  if (document.readyState === "loading") {{
    document.addEventListener("DOMContentLoaded", create);
  }} else {{
    create();
  }}
  // Capture phase: show the bar even if the page's own handlers stop the click.
  document.addEventListener("click", (event) => {{
    if (isPlainLinkClick(event)) show();
  }}, true);
  // Covers navigations that do not start from a link click, such as reloads and form posts.
  window.addEventListener("beforeunload", show);
  window.addEventListener("pageshow", hide);
}})();
"""


def page_loading_head_html(language: str = i18n.DEFAULT_LANGUAGE) -> str:
    label = i18n.default_catalogue().translate(language, "connection.page_loading")
    encoded = json.dumps(label).replace("<", "\\u003c")
    return f"""<style>
#page-loading-bar {{
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    overflow: hidden;
    z-index: 2147483000;
    pointer-events: none;
    opacity: 0;
    transition: opacity 150ms ease-in;
}}
#page-loading-bar.active {{ opacity: 1; }}
#page-loading-bar span {{
    display: block;
    height: 100%;
    width: 35%;
    background: var(--wildl-gold, #c9a227);
    animation: page-loading-slide 1.1s ease-in-out infinite;
}}
@keyframes page-loading-slide {{
    from {{ transform: translateX(-100%); }}
    to {{ transform: translateX(300%); }}
}}
@media (prefers-reduced-motion: reduce) {{
    #page-loading-bar span {{ animation-duration: 3s; }}
}}
</style>
<script>window.wildlPageLoadingLabel = {encoded};\n{_PAGE_LOADING_SCRIPT}</script>"""
