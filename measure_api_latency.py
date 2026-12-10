"""Measure one real whisper-1 request per final interview answer."""
import argparse
import hashlib
import json
import statistics
import time
import wave
from pathlib import Path

import requests
from compare_whisper import get_key

FOLDER = Path.cwd() / "runs/final_spoken"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    jobs = []
    for number in range(1, 6):
        path = FOLDER / f"answer{number:02}.wav"
        audio = path.read_bytes()
        with wave.open(str(path)) as wav:
            duration = wav.getnframes() / wav.getframerate()
        digest = hashlib.sha256(audio).hexdigest()
        receipt = FOLDER / "api_latency" / f"{path.stem}_{digest}.json"
        jobs.append((path.name, audio, duration, receipt))
    print(f"음성 5개, 총 {sum(j[2] for j in jobs):.1f}초, 새 요청 {sum(not j[3].exists() for j in jobs)}건")
    if args.check:
        return
    key = get_key()
    if not key:
        raise SystemExit("OPENAI_API_KEY 설정을 확인하세요.")
    results = []
    for name, audio, duration, receipt in jobs:
        if receipt.exists():
            result = json.loads(receipt.read_text(encoding="utf-8"))
        else:
            receipt.parent.mkdir(exist_ok=True)
            start = time.perf_counter()
            response = requests.post("https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": "Bearer " + key},
                files={"file": (name, audio, "audio/wav")},
                data={"model": "whisper-1", "language": "ko"}, timeout=(10, 90))
            response.raise_for_status()
            transcript = response.json()["text"]
            elapsed = time.perf_counter() - start
            result = dict(file=name, audio_seconds=duration, api_seconds=elapsed, text=transcript)
            temp = receipt.with_suffix(".tmp")
            temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(receipt)
        print(f"{name}: {result['api_seconds']:.2f}초", flush=True)
        results.append(result["api_seconds"])
    print(f"API 중앙값 {statistics.median(results):.2f}초 (음성 5개, 각 1회)")


if __name__ == "__main__":
    main()
