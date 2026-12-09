"""Record 24 new training clips and assemble a separate 36-row manifest."""
import argparse
import csv
import hashlib
import time
from pathlib import Path

import soundfile as sf
from stt import ROOT, normalize, prompts, wav

OUT = ROOT / "runs" / "v2_train"
SCRIPT = """임베딩|문장을 임베딩 벡터로 변환했습니다.
캐시 만료|캐시 만료 시간을 짧게 설정한 이유가 있습니다.
추론|첫 번째 추론에는 시간이 더 걸렸습니다.
RAG|래그로 찾은 문서에서 근거를 확인했습니다.
LoRA|로라를 적용한 이유는 무엇인가요?
임베딩|질문과 문서에 같은 임베딩 모델을 썼습니다.
캐시 만료|조회가 몰리는 시간과 캐시 만료 시점이 겹쳤습니다.
QLoRA|큐로라로 학습할 때 배치 크기를 줄였습니다.
파인튜닝|파인튜닝 전에는 어떤 오류가 자주 발생했나요?
임베딩|검색을 위해 질문을 먼저 임베딩했습니다.
캐시 만료|캐시 만료 여부를 먼저 확인합니다.
추론|음성 인식 모델의 추론 속도를 측정했습니다.
RAG|검색 정확도가 래그의 답변 품질에 영향을 줬습니다.
임베딩|임베딩 차원이 달라서 비교하기 어려웠습니다.
캐시 만료|사용자가 많을 때는 캐시 만료 시간을 늘렸습니다.
LoRA|로라 어댑터만 따로 저장해 두었습니다.
추론|학습할 때와 추론할 때의 메모리를 비교했습니다.
QLoRA|큐로라를 적용한 뒤 메모리 사용량을 확인했습니다.
임베딩|새 문서가 들어오면 임베딩을 다시 계산합니다.
캐시 만료|서버에서 캐시 만료 정책을 관리합니다.
RAG|래그를 도입하기 전에 검색 결과부터 확인했습니다.
파인튜닝|파인튜닝에 앞서 평가 기준을 정했습니다.
임베딩|임베딩 결과는 어디에 저장하셨나요?
캐시 만료|캐시 만료 이후에는 최신 결과를 다시 받아옵니다."""


def build_rows():
    old = prompts()
    rows = [(r["id"], r["term"], r["text"], wav(r)) for r in old if r["split"] == "train"]
    seen = {normalize(r["text"]) for r in old}
    dev = ROOT / "runs/human_dev/comparison.csv"
    with dev.open(encoding="utf-8-sig") as f:
        seen.update(normalize(r["reference"]) for r in csv.DictReader(f))
    for i, line in enumerate(SCRIPT.splitlines(), 1):
        term, text = line.split("|")
        if normalize(text) in seen:
            raise ValueError("중복 문장: " + text)
        seen.add(normalize(text))
        uid = f"v{i:02}"
        digest = hashlib.sha256(text.encode()).hexdigest()[:10]
        rows.append((uid, term, text, OUT / f"{uid}_{digest}.wav"))
    if len(rows) != 36:
        raise ValueError("기존 학습 데이터 12개를 확인하세요.")
    return rows


def record(rows):
    import sounddevice as sd
    for uid, term, text, path in rows[12:]:
        if path.exists():
            continue
        while True:
            print(f"\n{uid} / 24   {text}")
            choice = input("Enter 4초 / 6 또는 8 긴 녹음 / q 종료: ").strip().lower()
            if choice == "q":
                return
            if choice not in ("", "4", "6", "8"):
                continue
            seconds = int(choice or 4)
            print("1초 후 시작합니다.", flush=True)
            time.sleep(1)
            x = sd.rec(seconds * 16000, samplerate=16000, channels=1, dtype="float32")
            print(f"지금 읽어 주세요 ({seconds}초).", flush=True)
            sd.wait()
            tail = x[-3200:].astype("float64")
            if (tail ** 2).mean() ** 0.5 > 0.004:
                print("마지막 0.2초에 소리가 잡혔어요. 끝말이 잘렸다면 r → 6으로 다시 녹음하세요.")
            while True:
                sd.play(x, 16000)
                sd.wait()
                key = input("s 저장 / r 다시 녹음 / Enter 다시 듣기 / q 종료: ").strip().lower()
                if key in ("s", "r", "q"):
                    break
            if key == "q":
                return
            if key == "s":
                if abs(x).max() < 0.005:
                    print("소리가 너무 작습니다. 마이크를 확인하세요.")
                    continue
                temp = path.with_suffix(".tmp.wav")
                sf.write(temp, x, 16000, subtype="PCM_16")
                temp.replace(path)
                break


def check(rows):
    valid = []
    for uid, term, text, path in rows:
        if not path.exists():
            continue
        audio, rate = sf.read(path)
        if rate != 16000 or audio.ndim != 1 or len(audio) not in (64000, 96000, 128000) or abs(audio).max() < 0.005:
            raise ValueError("녹음 확인 필요: " + uid)
        valid.append((uid, term, text, path.relative_to(ROOT).as_posix(),
                      hashlib.sha256(path.read_bytes()).hexdigest()))
    print(f"기존 {sum(r[0].startswith('a') for r in valid)}/12, 신규 {sum(r[0].startswith('v') for r in valid)}/24")
    if len(valid) == 36:
        if len({r[-1] for r in valid}) != 36:
            raise ValueError("중복 음성 확인 필요")
        dest = OUT / "train.csv"
        temp = dest.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "term", "text", "file", "sha256"])
            writer.writerows(valid)
        temp.replace(dest)
        print("학습 목록 준비 완료:", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["record", "check"])
    args = parser.parse_args()
    rows = build_rows()
    if args.mode == "record":
        OUT.mkdir(parents=True, exist_ok=True)
        record(rows)
    check(rows)
