"""Record, adapt and evaluate Korean Whisper on the same desktop."""
import argparse
import csv
import hashlib
import json
import random
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "openai/whisper-base"
RATE = 16000


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def distance(left, right):
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        previous, row = row, [i]
        for j, b in enumerate(right, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j-1] + (a != b)))
    return row[-1]


def prompts():
    with (ROOT / "prompts.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    texts = [normalize(r["text"]) for r in rows]
    ids = [r["id"] for r in rows]
    if len(set(texts)) != len(rows) or len(set(ids)) != len(rows) or not all(texts):
        raise ValueError("문장과 ID는 비어 있거나 중복될 수 없습니다.")
    return rows


def wav(row):
    return ROOT / "audio" / (row["id"] + ".wav")


def record():
    import sounddevice as sd
    import soundfile as sf
    (ROOT / "audio").mkdir(exist_ok=True)
    for row in prompts():
        path = wav(row)
        if path.exists():
            continue
        print(f"\n{row['id']}  {row['text']}")
        if input("Enter 녹음 / q 종료: ").lower() == "q":
            break
        while True:
            print("지금 읽어 주세요 (8초).")
            audio = sd.rec(8 * RATE, samplerate=RATE, channels=1, dtype="float32")
            sd.wait()
            sd.play(audio, RATE)
            sd.wait()
            if input("대본대로 들렸으면 Enter, 다시 녹음하려면 r: ").lower() != "r":
                temp = path.with_suffix(".tmp.wav")
                sf.write(temp, audio, RATE)
                temp.replace(path)
                break


def experiment():
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    rows = prompts()
    for row in rows:
        if not wav(row).is_file():
            raise SystemExit(f"먼저 녹음하세요: {row['id']}")
    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("학습 장치:", device)
    processor = WhisperProcessor.from_pretrained(BASE, language="korean", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(BASE).to(device)
    model.generation_config.forced_decoder_ids = None
    features = {}
    for row in rows:
        samples, rate = sf.read(wav(row), dtype="float32")
        if rate != RATE or samples.ndim != 1 or not 0 < len(samples) <= 30 * RATE:
            raise ValueError(f"16kHz mono, 30초 이내 WAV가 필요합니다: {wav(row)}")
        features[row["id"]] = processor.feature_extractor(samples, sampling_rate=RATE,
                                                           return_tensors="pt").input_features

    def evaluate():
        model.eval()
        details = []
        errors = chars = hits = 0
        with torch.inference_mode():
            for row in rows:
                if row["split"] != "test":
                    continue
                ids = model.generate(features[row["id"]].to(device), language="ko",
                                     task="transcribe", do_sample=False, num_beams=1, max_new_tokens=120)
                prediction = processor.batch_decode(ids, skip_special_tokens=True)[0]
                ref, hyp = normalize(row["text"]), normalize(prediction)
                errors += distance(ref, hyp)
                chars += len(ref)
                hit = normalize(row["term"]) in hyp
                hits += int(hit)
                details.append(dict(row, prediction=prediction, term_found=hit))
        return dict(cer=errors/chars, keyword_hits=hits, n=len(details), examples=details)

    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    from datetime import datetime
    run = out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run.mkdir()
    def save(name, result):
        (run / name).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    save("inputs.json", {r["id"]: hashlib.sha256(wav(r).read_bytes()).hexdigest() for r in rows})
    save("baseline.json", evaluate())
    # Freeze the encoder to keep this first small-data experiment inexpensive.
    model.freeze_encoder()
    model.train()
    model.model.encoder.eval()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5)
    train = [r for r in rows if r["split"] == "train"]
    for epoch in range(2):
        random.shuffle(train)
        for row in train:
            labels = processor.tokenizer(row["text"], return_tensors="pt").input_ids[:, 1:].to(device)
            optimizer.zero_grad()
            loss = model(input_features=features[row["id"]].to(device), labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        print(f"epoch {epoch+1}/2 완료")
    model.save_pretrained(run / "model")
    processor.save_pretrained(run / "model")
    result = evaluate()
    save("adapted.json", result)
    print(run, "CER", result["cer"], "용어 적중", result["keyword_hits"], "/", result["n"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["record", "run", "check"])
    command = parser.parse_args().command
    if command == "record":
        record()
    elif command == "run":
        experiment()
    else:
        for row in prompts():
            print(row["id"], "OK" if wav(row).exists() else "-", row["text"])
