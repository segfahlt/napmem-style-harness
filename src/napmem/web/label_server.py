"""A local web page for labelling captured episodes and records.

``napmem labels serve`` starts this on 127.0.0.1 and opens a browser. It is a
thin HTTP layer over :mod:`napmem.derived.labels` -- the same module the CLI and
TUI use -- so a label applied here is identical on disk. Stdlib only
(``http.server``), no new dependencies, bound to localhost (it's a single-user
local tool; nothing is exposed to the network).

Endpoints:
- ``GET /``              -- the page (one embedded HTML/JS file)
- ``GET /api/targets``   -- pending targets as JSON (export_targets)
- ``GET /api/summary``   -- {labelled, pending} counts
- ``POST /api/label``    -- {"id", "verdict", "corrected_text"?, "note"?, "rating"?}
"""

from __future__ import annotations

import hmac
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from napmem.derived import labels as L

_MAX_BODY_BYTES = 1_048_576

_PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>napmem · label</title>
<style>
  :root { --bg:#0e1116; --panel:#161b22; --fg:#c9d1d9; --dim:#8b949e; --accent:#5cc8ff; --gold:#ffe165; --good:#3fb950; --bad:#f85149; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; background:var(--bg); color:var(--fg); }
  header { padding:10px 16px; border-bottom:1px solid #21262d; display:flex; gap:16px; align-items:center; }
  header b { color:var(--accent); }
  .prog { color:var(--dim); }
  main { max-width:960px; margin:0 auto; padding:20px; }
  .card { background:var(--panel); border:1px solid #21262d; border-radius:8px; padding:18px; }
  .kind { color:var(--gold); font-weight:bold; text-transform:uppercase; font-size:12px; letter-spacing:.5px; }
  .title { margin:6px 0 12px; color:var(--fg); word-break:break-word; }
  .body { white-space:pre-wrap; background:#0b0e13; border:1px solid #21262d; border-radius:6px; padding:12px; max-height:340px; overflow:auto; color:#adbac7; }
  .meta { color:var(--dim); font-size:12px; margin-top:8px; }
  .btns { display:flex; flex-wrap:wrap; gap:8px; margin-top:16px; }
  button { font:inherit; background:#21262d; color:var(--fg); border:1px solid #30363d; border-radius:6px; padding:8px 14px; cursor:pointer; }
  button:hover { border-color:var(--accent); }
  button.good:hover { border-color:var(--good); color:var(--good); }
  button.bad:hover { border-color:var(--bad); color:var(--bad); }
  input[type=text] { width:100%; background:#0b0e13; color:var(--fg); border:1px solid #30363d; border-radius:6px; padding:8px; margin-top:10px; font:inherit; }
  .empty { color:var(--dim); text-align:center; padding:40px; }
  .toast { position:fixed; right:16px; bottom:16px; background:var(--panel); border:1px solid #30363d; border-radius:6px; padding:8px 14px; opacity:0; transition:opacity .2s; }
  .toast.show { opacity:1; }
</style></head>
<body>
<header><b>napmem · label</b> <span class="prog" id="prog"></span></header>
<main><div id="root"></div></main>
<div class="toast" id="toast"></div>
<script>
let queue = [], idx = 0, summary = {labelled:0, pending:0};
const root = document.getElementById('root');
const prog = document.getElementById('prog');
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const CSRF_TOKEN = __NAPMEM_CSRF_TOKEN__;

async function load() {
  const [t, s] = await Promise.all([
    fetch('/api/targets').then(r => r.json()),
    fetch('/api/summary').then(r => r.json())
  ]);
  queue = t.targets; summary = s; idx = 0; render();
}
function render() {
  prog.textContent = `${summary.labelled} labelled · ${summary.pending} pending`;
  const t = queue[idx];
  if (!t) { root.innerHTML = '<div class="empty">Nothing left to label.</div>'; return; }
  const content = typeof t.content === 'object' ? (t.content.text || JSON.stringify(t.content, null, 2)) : t.content;
  const isEp = t.kind === 'episode';
  const btns = isEp
    ? `<button class="good" onclick="label('good')">good</button>
       <button class="bad" onclick="label('bad')">bad</button>
       ${[1,2,3,4,5].map(n => `<button onclick="label('confirm',null,${n})">${n}</button>`).join('')}
       <button onclick="skip()">skip</button>`
    : `<button onclick="label('confirm')">confirm</button>
       <button class="bad" onclick="label('reject')">wrong</button>
       <button onclick="label('retire')">outdated</button>
       ${t.kind === 'node' ? '<button onclick="edit()">edit…</button>' : ''}
       <button onclick="skip()">skip</button>`;
  root.innerHTML = `<div class="card">
    <div class="kind">${esc(t.kind)}</div>
    <div class="title">${esc(t.source_snippet || content.slice(0,120))}</div>
    <div class="body">${esc(content)}</div>
    <div class="meta">id ${esc(t.id)} · ${esc(t.classification)}${t.episode ? ' · episode ' + esc(t.episode.slice(0,8)) : ''}</div>
    <div class="btns">${btns}</div>
    <div id="editbox"></div>
  </div>`;
}
async function label(verdict, corrected_text, rating) {
  const t = queue[idx];
  const body = { id: t.id, verdict };
  if (corrected_text) body.corrected_text = corrected_text;
  if (rating) body.rating = rating;
  const r = await fetch('/api/label', {
    method:'POST',
    headers:{'content-type':'application/json', 'x-napmem-token': CSRF_TOKEN},
    body: JSON.stringify(body)
  }).then(r => r.json());
  toast(r.ok ? 'saved' : ('error: ' + (r.error || '?')));
  if (r.ok) {
    summary.labelled++; summary.pending = Math.max(0, summary.pending - 1);
    idx++; render();
  }
}
function skip() { idx++; render(); }
function edit() {
  const t = queue[idx];
  const cur = typeof t.content === 'object' ? (t.content.text || '') : '';
  const box = document.getElementById('editbox');
  box.textContent = '';
  const inp = document.createElement('input');
  inp.type = 'text';
  inp.id = 'editin';
  inp.placeholder = 'replacement text -- Enter to save';
  inp.value = cur;
  box.appendChild(inp);
  inp.focus();
  inp.onkeydown = e => { if (e.key === 'Enter') label('correct', inp.value); };
}
function toast(msg) { const el = document.getElementById('toast'); el.textContent = msg; el.classList.add('show'); setTimeout(() => el.classList.remove('show'), 1200); }
document.addEventListener('keydown', e => { if (e.target.tagName === 'INPUT') return; if (e.key === 'n') skip(); });
load();
</script></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    home: Optional[Path] = None
    csrf_token: str = ""
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")

    def log_message(self, *args):  # silence the default request logging
        pass

    def _valid_host_and_origin(self) -> bool:
        host_hdr = (self.headers.get("host") or "").strip()
        if host_hdr:
            parsed_host = urlparse(f"http://{host_hdr}").hostname or ""
            if parsed_host.lower() not in self.allowed_hosts:
                return False
        origin = (self.headers.get("origin") or "").strip()
        if origin:
            parsed_origin = urlparse(origin)
            if parsed_origin.scheme != "http" or (parsed_origin.hostname or "").lower() not in self.allowed_hosts:
                return False
        return True

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, default=str).encode("utf-8"), "application/json")

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if not self._valid_host_and_origin():
            self._json({"ok": False, "error": "forbidden host or origin"}, code=403)
            return
        if self.path in ("/", "/index.html"):
            page = _PAGE.replace("__NAPMEM_CSRF_TOKEN__", json.dumps(self.csrf_token))
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/targets":
            try:
                targets = L.export_targets(self.home, pending_only=True)
            except Exception as exc:  # noqa: BLE001
                self._json({"targets": [], "error": str(exc)})
                return
            self._json({"targets": targets})
        elif self.path == "/api/summary":
            try:
                all_t = L.export_targets(self.home)
                pend = L.export_targets(self.home, pending_only=True)
            except Exception:  # noqa: BLE001
                self._json({"labelled": 0, "pending": 0})
                return
            self._json({"labelled": len(all_t) - len(pend), "pending": len(pend)})
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        if not self._valid_host_and_origin():
            self._json({"ok": False, "error": "forbidden host or origin"}, code=403)
            return
        if self.path != "/api/label":
            self._send(404, b"not found", "text/plain")
            return
        ctype = (self.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self._json({"ok": False, "error": "content-type must be application/json"}, code=415)
            return
        provided_token = (self.headers.get("x-napmem-token") or "").strip()
        if self.csrf_token and not hmac.compare_digest(provided_token, self.csrf_token):
            self._json({"ok": False, "error": "missing or invalid CSRF token"}, code=403)
            return
        try:
            length = int(self.headers.get("content-length", 0))
            if length < 0 or length > _MAX_BODY_BYTES:
                self._json({"ok": False, "error": "invalid content-length"}, code=413 if length > _MAX_BODY_BYTES else 400)
                return
            data = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(data, dict):
                self._json({"ok": False, "error": "body must be a JSON object"}, code=400)
                return
        except Exception:  # noqa: BLE001
            self._json({"ok": False, "error": "bad request body"}, code=400)
            return
        try:
            tid = data["id"]
            verdict = data.get("verdict")
            corrected = data.get("corrected_text")
            rating = data.get("rating")
            note = data.get("note")
            target = next((r for r in L.export_targets(self.home) if r["id"] == tid), None)
            if target is None:
                self._json({"ok": False, "error": f"unknown target {tid}"}, code=404)
                return
            if target["kind"] == "episode":
                L.label_episode(self.home, tid, verdict or "confirm", note=note, rating=rating)
            else:
                L.label_record(self.home, tid, verdict or ("correct" if corrected else "confirm"),
                               corrected_text=corrected, reason=note)
            self._json({"ok": True})
        except Exception as exc:  # noqa: BLE001 - report, never crash the server
            self._json({"ok": False, "error": str(exc)}, code=500)


def make_server(home: Optional[Path] = None, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    """Create (but don't start) the labelling server. ``port=0`` picks a free one."""
    token = secrets.token_urlsafe(24)
    allowed = tuple({host.lower(), "127.0.0.1", "localhost", "::1"})
    handler = type("_BoundHandler", (_Handler,), {"home": home, "csrf_token": token, "allowed_hosts": allowed})
    server = ThreadingHTTPServer((host, port), handler)
    server.csrf_token = token  # type: ignore[attr-defined]
    return server


def serve(home: Optional[Path] = None, host: str = "127.0.0.1", port: int = 8765,
          open_browser: bool = True) -> None:
    """Run the labelling page until Ctrl-C, optionally opening a browser."""
    server = make_server(home, host, port)
    addr, actual_port = server.server_address[:2]
    url = f"http://{addr}:{actual_port}/"
    print(f"labelling page at {url}  (Ctrl-C to stop)")
    if open_browser:
        try:
            from napmem.osutil import open_url

            # Delay a touch so the server is listening before the browser hits it.
            threading.Timer(0.4, lambda: open_url(url)).start()
        except Exception:  # noqa: BLE001
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


def start_background(home: Optional[Path] = None, host: str = "127.0.0.1",
                     port: int = 8765, open_browser: bool = True):
    """Start the labelling server on a daemon thread and return ``(server, url)``.

    For opening the page from inside a running session (``/label-web``) without
    blocking it. Raises ``OSError`` if the port is already in use -- the caller
    can then just open the URL (a server is presumably already running there).
    Stop it with ``server.shutdown()``; the daemon thread dies with the process.
    """
    server = make_server(home, host, port)
    addr, actual_port = server.server_address[:2]
    url = f"http://{addr}:{actual_port}/"
    thread = threading.Thread(target=server.serve_forever, daemon=True,
                              name="napmem-label-web")
    thread.start()
    if open_browser:
        try:
            from napmem.osutil import open_url

            threading.Timer(0.4, lambda: open_url(url)).start()
        except Exception:  # noqa: BLE001
            pass
    return server, url


# One background server per process, so /label-web twice doesn't fight for the port.
_running: dict = {}


def open_label_web(home: Optional[Path] = None, port: int = 8765,
                   say=print) -> str:
    """Start (once) the labelling page in the background and open it. Returns the URL.

    Safe to call repeatedly: reuses the server already started in this process,
    and if the port is taken by another process it just opens the URL. ``say``
    is the front-end's output sink (echo / transcript writer).
    """
    from napmem.osutil import open_url

    if "server" in _running:
        url = _running["url"]
        open_url(url)
        say(f"labelling page (already running): {url}")
        return url
    try:
        server, url = start_background(home, port=port, open_browser=True)
        _running["server"] = server
        _running["url"] = url
        say(f"labelling page started at {url}  (close this session to stop it)")
        return url
    except OSError:
        # Port already served by something else -- just open it.
        url = f"http://127.0.0.1:{port}/"
        open_url(url)
        say(f"labelling page already served at {url} -- opened it")
        return url
