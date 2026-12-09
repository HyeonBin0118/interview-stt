"""Compare existing Whisper results with the interview app's whisper-1 settings."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import requests
from stt import ROOT, distance, normalize, prompts, wav


def get_key():
    env_path = Path.home() / "Desktop/AI_LAB/git/mock-interview-ai/.env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "OPENAI_API_KEY":
                return value.strip().strip("'\x22")
    return os.getenv("OPENAI_API_KEY")


def transcribe(path, cache):
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))["text"]
    key = get_key()
    if not key:
        raise SystemExit("기존 앱의 OPENAI_API_KEY 설정을 확인하세요.")
    try:
        with path.open("rb") as audio:
            response = requests.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": "Bearer " + key},
                files={"file": (path.name, audio, "audio/wav")},
                data={"model": "whisper-1", "language": "ko"},
                timeout=(10, 90),
            )
    except requests.RequestException as exc:
        raise SystemExit(f"연결 실패: {type(exc).__name__}. 저장된 결과는 유지됩니다.") from None
    if not response.ok:
        raise SystemExit(f"API 오류 HTTP {response.status_code} ({path.name})")
    text = response.json()["text"]
    temp = cache.with_suffix(".tmp")
    temp.write_text(json.dumps({"text": text}, ensure_ascii=False), encoding="utf-8")
    temp.replace(cache)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "b05", "all"])
    parser.add_argument("--run", default="20261208-181638-296260")
    args = parser.parse_args()
    run = ROOT / "runs" / args.run
    hashes = json.loads((run / "inputs.json").read_text(encoding="utf-8"))
    rows = prompts()
    for row in rows:
        if hashlib.sha256(wav(row).read_bytes()).hexdigest() != hashes[row["id"]]:
            raise SystemExit("이전 실험과 다른 녹음: " + row["id"])
    models = {}
    for name in ("baseline", "adapted"):
        data = json.loads((run / f"{name}.json").read_text(encoding="utf-8"))
        models[name] = {r["id"]: r["prediction"].strip() for r in data["examples"]}
        for r in data["examples"]:
            if not any(x["id"] == r["id"] and x["text"] == r["text"] for x in rows):
                raise SystemExit("대본 변경: " + r["id"])
    folder = run / "whisper-1-ko"
    if args.mode != "check":
        folder.mkdir(exist_ok=True)
    report = []
    for row in rows:
        uid = row["id"]
        if args.mode != "all" and uid != "b05":
            continue
        print(uid, "대본:", row["text"])
        result = dict(row)
        for name, predictions in models.items():
            result[name] = predictions.get(uid, "")
            if result[name]:
                print(name, result[name])
        if args.mode == "check":
            print("확인 완료:", len(rows), "개 녹음. API 호출 없음.")
            return
        cache = folder / (hashes[uid] + ".json")
        result["api"] = transcribe(wav(row), cache)
        print("whisper-1:", result["api"], flush=True)
        report.append(result)
    output = folder / f"{args.mode}.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    if args.mode == "all":
        test = [r for r in report if r["split"] == "test"]
        for name in ("baseline", "adapted", "api"):
            hits = sum(normalize(r["term"]) in normalize(r[name]) for r in test)
            errors = sum(distance(normalize(r["text"]), normalize(r[name])) for r in test)
            size = sum(len(normalize(r["text"])) for r in test)
            print(f"{name}: 용어 {hits}/{len(test)}, CER {errors/size:.2%}")
    print(output)


if __name__ == "__main__":
    main()
