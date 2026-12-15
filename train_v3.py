"""Train a fresh Whisper-base decoder and evaluate against saved base/V1 predictions."""

import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, output, v1):
    sys.path.insert(0, str(root))
    from stt import BASE, distance, normalize

    train = read_csv(root / "runs/v2_train/train.csv")
    extra = [
        ("01_inference", "추론", "서비스에 적용하기 전에 추론 비용을 계산했습니다."),
        ("02_patent", "출원", "이 기술은 국내에 먼저 출원했습니다."),
        ("03_inference", "추론", "요청이 들어오면 바로 추론을 시작합니다."),
        ("04_patent", "출원", "출원 날짜를 서류에 적었습니다."),
        ("05_inference", "추론", "서버에서 추론 결과를 받았습니다."),
        ("06_patent", "출원", "출원 번호를 다시 확인했습니다."),
    ]
    for stem, term, text in extra:
        path = root / "runs/v3_train" / (stem + ".wav")
        wave, rate = sf.read(path)
        assert rate == 16000 and wave.shape == (64000,) and abs(wave).max() > 0.001
        train.append(
            dict(
                id="v3_" + stem,
                term=term,
                text=text,
                file=path.relative_to(root).as_posix(),
                sha256=digest(path),
            )
        )
    original = json.loads((v1 / "baseline.json").read_text(encoding="utf-8"))["examples"]
    adapted = {
        r["id"]: r for r in json.loads((v1 / "adapted.json").read_text(encoding="utf-8"))["examples"]
    }
    prior_hashes = json.loads((v1 / "inputs.json").read_text(encoding="utf-8"))
    tests = []
    for r in original:
        uid = r["id"]
        path = root / "audio" / (uid + ".wav")
        assert digest(path) == prior_hashes[uid]
        tests.append(
            ("original", path, r["term"], r["text"], r["prediction"], adapted[uid]["prediction"])
        )
    for r in read_csv(root / "runs/human_dev/comparison.csv"):
        tests.append(
            (
                "human_dev",
                root / "runs/human_dev" / r["file"],
                r["term"],
                r["reference"],
                r["base"],
                r["v1"],
            )
        )
    train_hashes = {r["sha256"] for r in train}
    assert len(train) == len(train_hashes) == 42 and len(tests) == 18
    assert all(digest(root / r["file"]) == r["sha256"] for r in train)
    assert train_hashes.isdisjoint(digest(t[1]) for t in tests)
    assert {normalize(r["text"]) for r in train}.isdisjoint(normalize(t[3]) for t in tests)
    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(BASE, language="korean", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(BASE).to(device)
    model.generation_config.forced_decoder_ids = None

    def features(path):
        audio, rate = sf.read(path, dtype="float32")
        assert rate == 16000 and audio.ndim == 1
        return processor.feature_extractor(audio, sampling_rate=rate, return_tensors="pt").input_features

    inputs = {r["id"]: features(root / r["file"]) for r in train}
    dest = output / datetime.now().strftime("v3-%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    with (dest / "train.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(train[0]))
        writer.writeheader()
        writer.writerows(train)
    model.freeze_encoder()
    model.train()
    model.model.encoder.eval()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5)
    losses = []
    for epoch in range(2):
        random.shuffle(train)
        total = 0
        for r in train:
            labels = processor.tokenizer(r["text"], return_tensors="pt").input_ids[:, 1:].to(device)
            optimizer.zero_grad()
            loss = model(input_features=inputs[r["id"]].to(device), labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        losses.append(total / len(train))
        print("epoch", epoch + 1, "average training loss", losses[-1], flush=True)
    model.save_pretrained(dest / "model")
    processor.save_pretrained(dest / "model")
    model.eval()
    results = []
    for dataset, path, term, ref, base, old in tests:
        with torch.inference_mode():
            tokens = model.generate(
                features(path).to(device),
                language="ko",
                task="transcribe",
                do_sample=False,
                num_beams=1,
                max_new_tokens=120,
            )
        pred = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
        results.append(
            dict(
                dataset=dataset,
                file=path.name,
                sha256=digest(path),
                term=term,
                reference=ref,
                base=base,
                v1=old,
                v3=pred,
            )
        )
    with (dest / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    metrics = {}
    aliases = {"RAG": ("래그", "RAG"), "QLoRA": ("큐로라", "QLoRA")}
    for dataset in ("original", "human_dev"):
        subset = [r for r in results if r["dataset"] == dataset]
        metrics[dataset] = {}
        for col in ("base", "v1", "v3"):
            hits = sum(
                any(normalize(a) in normalize(r[col]) for a in aliases.get(r["term"], (r["term"],)))
                for r in subset
            )
            errors = sum(distance(normalize(r["reference"]), normalize(r[col])) for r in subset)
            chars = sum(len(normalize(r["reference"])) for r in subset)
            metrics[dataset][col] = dict(
                hits=hits, n=len(subset), errors=errors, chars=chars, cer=errors / chars
            )
    (dest / "results.json").write_text(
        json.dumps(
            dict(
                metrics=metrics,
                loss=losses,
                seed=42,
                learning_rate=1e-5,
                epochs=2,
                steps=84,
                initial_model=BASE,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(dest, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--v1", default="20261208-181638-296260")
    args = parser.parse_args()
    root = args.root.resolve()
    run(root, args.output or root / "runs", root / "runs" / args.v1)
