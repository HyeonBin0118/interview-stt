"""Human development set. Keep separate from training and final evaluation."""
import argparse
import csv
from pathlib import Path
import soundfile as sf

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "human_dev"
LINES = [
    ("추론", "모델을 바꾼 뒤 추론 속도가 빨라졌습니다."),
    ("RAG", "래그를 사용해서 답변의 근거를 찾았습니다."),
    ("QLoRA", "그래픽 카드의 메모리가 부족해서 큐로라를 선택했습니다."),
    ("파인튜닝", "파인튜닝을 마친 뒤에도 같은 오류가 남았습니다."),
    ("임베딩", "검색 결과를 개선하려고 임베딩 모델을 바꿨습니다."),
    ("캐시 만료", "캐시 만료 시점을 요청마다 다르게 설정했습니다."),
    ("RAG", "기존 검색 기능에 래그를 추가한 이유가 궁금합니다."),
    ("임베딩", "긴 문서는 여러 조각으로 나눈 뒤 임베딩했습니다."),
    ("추론", "사용자가 기다리는 시간에는 추론 외에 어떤 작업이 포함되나요?"),
    ("캐시 만료", "공고가 변경되면 캐시 만료 전에 데이터를 갱신합니다."),
    ("파인튜닝", "학습 문장을 늘리면 파인튜닝 결과도 좋아질까요?"),
    ("QLoRA", "로라와 큐로라 중 어떤 방법을 사용하셨나요?"),
]


def record(folder):
    import sounddevice as sd
    folder.mkdir(parents=True, exist_ok=True)
    for i, (term, text) in enumerate(LINES, 1):
        path = folder / f"h{i:02}.wav"
        if path.exists():
            continue
        while True:
            print(f"\n{i}/{len(LINES)}  {text}")
            if input("Enter 녹음 시작 / q 종료: ").strip().lower() == "q":
                return
            print("지금 읽어 주세요 (8초).", flush=True)
            audio = sd.rec(8 * 16000, samplerate=16000, channels=1, dtype="float32")
            sd.wait()
            while True:
                sd.play(audio, 16000)
                sd.wait()
                action = input("s 저장 / r 재녹음 / q 종료 / Enter 다시 듣기: ").strip().lower()
                if action in {"s", "r", "q"}:
                    break
            if action == "q":
                return
            if action == "s":
                temp = path.with_suffix(".tmp.wav")
                sf.write(temp, audio, 16000)
                temp.replace(path)
                break
    print("녹음 완료. python human_dev.py compare")


def compare(folder, v1):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    rows = []
    for i, (term, text) in enumerate(LINES, 1):
        path = folder / f"h{i:02}.wav"
        if path.exists():
            rows.append(dict(file=path.name, term=term, reference=text))
    if not rows:
        raise SystemExit("먼저 녹음하세요.")
    processor = WhisperProcessor.from_pretrained(v1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, source in [("base", "openai/whisper-base"), ("v1", v1)]:
        model = WhisperForConditionalGeneration.from_pretrained(source, local_files_only=True)
        model.to(device).eval()
        model.config.forced_decoder_ids = None
        model.generation_config.forced_decoder_ids = None
        for row in rows:
            audio, rate = sf.read(folder / row["file"], dtype="float32")
            inputs = processor.feature_extractor(audio, sampling_rate=rate,
                return_attention_mask=True, return_tensors="pt").to(device)
            with torch.inference_mode():
                ids = model.generate(**inputs, language="ko", task="transcribe",
                                     num_beams=1, do_sample=False, max_new_tokens=120)
            row[name] = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        del model
    for row in rows:
        print(row["file"], row["reference"], "\n  base:", row["base"], "\n  V1:", row["v1"])
    output = folder / "comparison.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["record", "compare"])
    args = parser.parse_args()
    if args.mode == "record":
        record(OUT)
    else:
        compare(OUT, ROOT / "runs" / "20261208-181638-296260" / "model")
