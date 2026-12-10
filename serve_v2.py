"""Serve the local interview Whisper model on Windows loopback."""
import argparse
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from transformers import pipeline

ORIGINS = {"http://localhost:8000", "http://127.0.0.1:8000"}
LIMIT = 24 * 1024 * 1024


def handler_for(recognizer):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            origin = self.headers.get("Origin")
            if origin in ORIGINS:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"status": "ready", "model": "local-v2", "device": "cuda"})
            else:
                self.reply(404, {"error": "Unknown path"})

        def do_OPTIONS(self):
            if self.headers.get("Origin") not in ORIGINS:
                return self.reply(403, {"error": "Origin denied"})
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_POST(self):
            if self.path != "/transcribe":
                return self.reply(404, {"error": "Unknown path"})
            if self.headers.get("Origin") and self.headers["Origin"] not in ORIGINS:
                return self.reply(403, {"error": "Origin denied"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if not 0 < length <= LIMIT:
                return self.reply(400, {"error": "Invalid audio length"})
            data = self.rfile.read(length)
            try:
                pcm = subprocess.run(
                    ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                     "-protocol_whitelist", "pipe", "-i", "pipe:0", "-map", "0:a:0",
                     "-t", "301", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
                    input=data, capture_output=True, check=True, timeout=25).stdout
                samples = np.frombuffer(pcm, dtype="<f4").copy()
                if not 0 < len(samples) <= 300*16000:
                    return self.reply(400, {"error": "Use audio up to 5 minutes"})
            except (subprocess.SubprocessError, ValueError):
                return self.reply(400, {"error": "Audio decoding failed"})
            try:
                with lock:
                    text = recognizer(samples, generate_kwargs={"language": "ko", "task": "transcribe",
                                      "num_beams": 1, "do_sample": False})["text"].strip()
            except RuntimeError:
                return self.reply(500, {"error": "GPU transcription failed"})
            self.reply(200, {"answer_text": text})

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path.cwd()/"runs/v2-20261210-124002-549701/model")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not args.model.is_dir() or not torch.cuda.is_available():
        raise SystemExit("V2 모델 폴더와 CUDA 가상환경을 확인하세요.")
    recognizer = pipeline("automatic-speech-recognition", model=str(args.model.resolve()), device=0,
                          chunk_length_s=30, stride_length_s=(2, 2))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(recognizer))
    print(f"V2 ready: http://127.0.0.1:{args.port}/health", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
