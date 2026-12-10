"""Collect spontaneous answers and transcribe them by ear before model comparison."""
import argparse
from pathlib import Path
import time

import sounddevice as sd
import soundfile as sf

RATE = 16000
SECONDS = 30
QUESTIONS = [
    "코딩 도우미에 연결할 모델을 고를 때 무엇을 비교했고, 왜 그 모델을 선택했나요?",
    "모의 면접에서 같은 공고를 여러 번 분석하지 않도록 어떻게 구현했나요?",
    "문서 검색 시스템이 엉뚱한 답을 내놓으면 어느 단계부터 확인하겠어요?",
    "집에 있는 그래픽 카드로 언어 모델을 학습할 때 가장 큰 제약과 해결 방법은 무엇이었나요?",
    "모의 면접의 음성인식 결과를 사용자가 직접 수정할 수 있게 만든 이유는 무엇인가요?",
]
OUT = Path(__file__).resolve().parent / "runs" / "final_spoken"


def record_one(path):
    input("Enter를 누르고 1초 뒤 자연스럽게 답하세요. 최대 30초입니다.")
    time.sleep(1)
    audio = sd.rec(SECONDS * RATE, samplerate=RATE, channels=1, dtype="float32", blocking=False)
    start = time.monotonic()
    try:
        input("녹음 중 · 답을 마치면 Enter: ")
    finally:
        sd.stop()
    length = min(len(audio), int((time.monotonic() - start) * RATE))
    data = audio[:length]
    if length < RATE or abs(data).max() < 0.005:
        print("유효한 음성이 너무 짧거나 작습니다. 다시 녹음하세요.")
        return
    temp = path.with_suffix(".tmp.wav")
    sf.write(temp, data, RATE, subtype="PCM_16")
    temp.replace(path)


def collect(index):
    OUT.mkdir(exist_ok=True, parents=True)
    wav = OUT / f"answer{index:02}.wav"
    ref = wav.with_suffix(".txt")
    if wav.exists() and ref.exists():
        print("이미 저장된 답변입니다.", wav.name)
        return
    print(f"질문 {index}: {QUESTIONS[index-1]}")
    while True:
        if not wav.exists():
            record_one(wav)
            if not wav.exists():
                continue
        audio, rate = sf.read(wav, dtype="float32")
        sd.play(audio, rate, blocking=True)
        print("실제로 말한 그대로 한 줄로 적으세요. Enter만 누르면 다시 듣습니다.")
        text = input("정답 자막 (q: 보류): ").strip()
        if text.lower() == "q":
            print("녹음은 저장됐습니다. 같은 명령으로 이어서 전사할 수 있습니다.")
            return
        if text:
            temp = ref.with_suffix(".tmp.txt")
            temp.write_text(text + "\n", encoding="utf-8")
            temp.replace(ref)
            print("정답 자막 저장 완료:", ref.name)
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", type=int, choices=range(1, len(QUESTIONS)+1))
    collect(parser.parse_args().question)
