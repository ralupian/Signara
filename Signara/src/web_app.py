from __future__ import annotations

import dataclasses
import html
import mimetypes
import os
import tempfile
import threading
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

from . import image_io, pipeline
from .presets import DEFAULT_PRESET, PRESETS, PRESET_SUBTITLES


MAX_UPLOAD_BYTES = 100 * 1024 * 1024


def _png_bytes(image: np.ndarray) -> bytes:
    if image.ndim == 3 and image.shape[2] == 4:
        encode_image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        ok, encoded = cv2.imencode(".png", encode_image)
    else:
        encode_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ok, encoded = cv2.imencode(".png", encode_image)
    if not ok:
        raise RuntimeError("Could not encode preview")
    return encoded.tobytes()


def _parse_multipart(body: bytes, content_type: str) -> dict[str, list]:
    message = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("ascii") + b"\r\n\r\n" + body
    )
    fields: dict[str, list] = {}
    if not message.is_multipart():
        return fields
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True)
        if payload is None:
            payload = b""
        fields.setdefault(name, []).append({
            "filename": part.get_filename(),
            "data": payload,
        })
    return fields


PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Signara</title>
  <style>
    :root { color-scheme: light; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: #f4f6f8; color: #1f2933; }
    main { max-width: 1100px; margin: 32px auto; padding: 0 20px 40px; }
    h1 { margin: 0 0 6px; } .muted { color: #667085; }
    .card { background: white; border: 1px solid #d0d7de; border-radius: 14px;
            padding: 20px; box-shadow: 0 8px 24px rgba(27,31,35,.06); margin-top: 18px; }
    form { display: grid; grid-template-columns: repeat(auto-fit,minmax(220px,1fr)); gap: 14px; }
    label { display: grid; gap: 6px; font-weight: 650; }
    input, select { width: 100%; box-sizing: border-box; padding: 10px; border-radius: 8px;
                    border: 1px solid #b7c0c9; background: white; }
    .check { grid-template-columns: auto 1fr; align-items: center; }
    .check input { width: auto; }
    button { border: 0; border-radius: 9px; padding: 11px 16px; background: #1677ff;
             color: white; font-weight: 700; cursor: pointer; }
    button:hover { background: #0958b9; }
    .actions { grid-column: 1/-1; display: flex; gap: 10px; align-items: center; }
    .error { border-left: 4px solid #d92d20; background: #fff1f0; color: #8a1c13;
             padding: 12px; border-radius: 8px; }
    .success { border-left: 4px solid #12b76a; background: #ecfdf3; color: #067647;
               padding: 12px; border-radius: 8px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    .preview { min-height: 320px; display: grid; place-items: center; border-radius: 10px;
               background: repeating-conic-gradient(#eee 0 25%, #fff 0 50%) 50% / 24px 24px;
               overflow: hidden; }
    .preview img { max-width: 100%; max-height: 520px; object-fit: contain; }
    @media(max-width:700px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
<main>
  <h1>Signara</h1>
  <div class="muted">Clean and extract handwritten signatures locally</div>
  <section class="card">
    <form action="/process" method="post" enctype="multipart/form-data">
      <label>Image
        <input type="file" name="image" accept=".png,.jpg,.jpeg,.bmp,.webp,.tif,.tiff" required>
      </label>
      <label>Preset
        <select name="preset">
__PRESET_OPTIONS__
        </select>
      </label>
      <label>Output scale
        <select name="scale">
          <option value="1">1x</option>
          <option value="2">2x</option>
          <option value="3">3x</option>
          <option value="4">4x</option>
        </select>
      </label>
      <label class="check">
        <input type="checkbox" name="transparent" value="1">
        <span>Transparent background</span>
      </label>
      <div class="actions"><button type="submit">Process image</button></div>
    </form>
  </section>
  __RESULT__
</main>
</body>
</html>
"""


class SignaraHandler(BaseHTTPRequestHandler):
    server_version = "Signara/6.2"

    def log_message(self, format: str, *args) -> None:
        print("%s - %s" % (self.address_string(), format % args))

    def _send_bytes(self, data: bytes, content_type: str, disposition: str | None = None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.end_headers()
        self.wfile.write(data)

    def _send_html(self, body: str, status: int = 200) -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_html(self._render_page())
        elif path == "/health":
            self._send_bytes(b'{"ok":true}', "application/json")
        elif path == "/preview/original":
            data = getattr(self.server, "original_preview", None)
            if data is None:
                self._send_html("No image processed yet", 404)
            else:
                self._send_bytes(data, "image/png")
        elif path == "/preview/result":
            data = getattr(self.server, "result_preview", None)
            if data is None:
                self._send_html("No image processed yet", 404)
            else:
                self._send_bytes(data, "image/png")
        elif path == "/download/result.png":
            data = getattr(self.server, "result_download", None)
            if data is None:
                self._send_html("No image processed yet", 404)
            else:
                self._send_bytes(data, "image/png", 'attachment; filename="signature-clean.png"')
        else:
            self._send_html("Not found", 404)

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/process":
            self._send_html("Not found", 404)
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
            self._send_html(self._render_page("Upload is missing or exceeds 100 MB.", 400), 400)
            return
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            self._send_html(self._render_page("Invalid upload request.", 400), 400)
            return

        body = self.rfile.read(content_length)
        fields = _parse_multipart(body, content_type)
        upload = fields.get("image", [{}])[0]
        filename = upload.get("filename")
        data = upload.get("data")
        if not filename or not data:
            self._send_html(self._render_page("Please choose an image.", 400), 400)
            return

        suffix = Path(filename).suffix.lower()
        if suffix not in image_io.SUPPORTED_EXTENSIONS:
            self._send_html(self._render_page("Unsupported image type.", 400), 400)
            return

        with tempfile.TemporaryDirectory(prefix="signara-") as temp_dir:
            input_path = Path(temp_dir) / ("upload" + suffix)
            input_path.write_bytes(data)
            try:
                source = image_io.load_image_bgr(input_path)
                preset_name = fields.get("preset", [{"data": DEFAULT_PRESET.encode()}])[0]["data"].decode()
                if preset_name not in PRESETS:
                    preset_name = DEFAULT_PRESET
                params = dataclasses.replace(PRESETS[preset_name])

                try:
                    scale = int(fields.get("scale", [{"data": b"1"}])[0]["data"].decode())
                except ValueError:
                    scale = 1
                params.output_scale = scale if scale in (1, 2, 3, 4) else 1
                params.transparent = bool(fields.get("transparent"))

                result = pipeline.process_image(source, params)
                self.server.original_preview = _png_bytes(source)
                self.server.result_preview = _png_bytes(result.image)
                self.server.result_download = _png_bytes(result.image)

                state = html.escape(result.detection_state)
                label = html.escape(result.overall_label)
                warning_text = "".join(
                    "<li>%s</li>" % html.escape(warning) for warning in result.warnings
                )
                result_html = (
                    '<section class="card"><div class="success">'
                    f"<strong>{label}</strong> &mdash; {state}"
                    "</div><div class=\"grid\" style=\"margin-top:16px\">"
                    '<div><strong>Original</strong><div class="preview"><img src="/preview/original" alt="Original"></div></div>'
                    '<div><strong>Cleaned result</strong><div class="preview"><img src="/preview/result" alt="Cleaned result"></div></div>'
                    "</div><p><a href=\"/download/result.png\"><button type=\"button\">Download PNG</button></a></p>"
                )
                if warning_text:
                    result_html += "<div><strong>Warnings</strong><ul>" + warning_text + "</ul></div>"
                result_html += "</section>"
                self._send_html(self._render_page(result=result_html))
            except Exception as exc:
                self._send_html(self._render_page("Processing failed: " + html.escape(str(exc)), 500), 500)

    def _render_page(self, message: str | None = None, status: int = 200, result: str = "") -> str:
        options = []
        for name in PRESETS:
            selected = " selected" if name == DEFAULT_PRESET else ""
            subtitle = html.escape(PRESET_SUBTITLES.get(name, ""))
            options.append(
                f'<option value="{html.escape(name)}"{selected}>{html.escape(name)} - {subtitle}</option>'
            )
        notice = ""
        if message:
            css = "error" if status >= 400 else "success"
            notice = f'<section class="card {css}">{html.escape(message)}</section>'
        return (
            PAGE.replace("__PRESET_OPTIONS__", "\n".join(options))
            .replace("__RESULT__", notice + result)
        )


def run_web(host: str = "0.0.0.0", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), SignaraHandler)
    print(f"Signara is running at http://{host}:{port}")
    print("In Codespaces, open the forwarded port in the Ports panel.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
