"""Pair TTS screening results by recording, independently of report order."""
import csv
from collections import Counter
from pathlib import Path

def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row["file"]: row for row in rows}
    if len(rows) != len(indexed) or not rows:
        raise ValueError(f"빈 파일 또는 중복 음성: {path}")
    return indexed


def compare(folder):
    local = read_rows(folder / "local_review.csv")
    api = read_rows(folder / "api_review.csv")
    if local.keys() != api.keys():
        raise ValueError("두 평가에서 사용한 파일 목록이 다릅니다.")
    counts = Counter()
    terms = Counter()
    pairs = []
    labels = {(True, True): "공통 검토", (True, False): "로컬만 검토",
              (False, True): "API만 검토", (False, False): "둘 다 표기 일치"}
    for filename, left in local.items():
        right = api[filename]
        if any(left[key] != right[key] for key in ("term", "spoken", "text")):
            raise ValueError(f"대본 불일치: {filename}")
        if any(row["status"] not in ("검토", "표기 일치") for row in (left, right)):
            raise ValueError("판정 확인 필요")
        flags = (left["status"] == "검토", right["status"] == "검토")
        category = labels[flags]
        counts[category] += 1
        if all(flags):
            terms[left["term"]] += 1
        pairs.append([category, left["term"], left["text"], left["prediction"],
                      right["prediction"], filename])
    with (folder / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["분류", "용어", "대본", "Whisper-base", "whisper-1", "파일"])
        writer.writerows(sorted(pairs, key=lambda r: list(labels.values()).index(r[0])))
    for category in labels.values():
        print(category, counts[category])
    print("공통 검토 용어", terms.most_common())


if __name__ == "__main__":
    compare(Path("runs/tts_dev"))
