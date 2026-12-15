"""Run with the interview-stt environment and the three-voice dataset."""

from pathlib import Path
import csv
import hashlib

import random
import subprocess
import sys


import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

import os

root = Path(__file__).resolve().parents[1]
tts = Path(os.getenv("TTS_DATA", root.parent / "ko-interview-tts"))
runs = root / "runs"
v2 = Path(os.getenv("V2_RUN", runs / "v2-20261210-124002-549701"))
dest = runs / "voice-study"
dest.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from stt import BASE, distance, normalize


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(name, rows):
    with (dest / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audio(path):
    if path.suffix == ".webm":
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "f32le",
                "pipe:1",
            ]
        )
        return np.frombuffer(raw, dtype="<f4").copy()
    x, rate = sf.read(path, dtype="float32")
    assert rate == 16000 and x.ndim == 1 and 0 < len(x) <= 480000
    return x


def augment(x, seed):
    rng = np.random.default_rng(seed)
    speed = rng.uniform(0.93, 1.07)
    gain = rng.uniform(-4, 2)
    snr = rng.uniform(22, 32)
    y = np.interp(np.arange(0, len(x), speed), np.arange(len(x)), x)
    y += rng.normal(size=len(y)) * np.sqrt(np.mean(y * y)) * 10 ** (-snr / 20)
    y *= 10 ** (gain / 20)
    y /= max(1, np.max(np.abs(y)) / 0.97)
    return y.astype("float32")


def evaluations():
    cases = []
    for r in read_csv(v2 / "comparison.csv"):
        folder = root / "audio" if r["dataset"] == "original" else runs / "human_dev"
        path = folder / r["file"]
        assert digest(path) == r["sha256"]
        cases.append(("terms", path, r["reference"], r["term"]))
    pairs = [
        ("01_inference", "추론 시간을 확인했습니다.", "추론"),
        ("02_patent", "출원 시간을 확인했습니다.", "출원"),
        ("03_patent_context", "발명한 기술을 특허로 출원했습니다.", "출원"),
        ("04_inference_context", "모델의 추론 속도를 측정했습니다.", "추론"),
    ]
    for stem, text, term in pairs:
        cases.append(("pairs", runs / "pair_check" / (stem + ".wav"), text, term))
    for path in sorted((runs / "final_spoken").glob("answer*.wav")):
        cases.append(("answers", path, path.with_suffix(".txt").read_text(encoding="utf-8").strip(), ""))
    cases.append(
        ("app", runs / "final_spoken/app_193034.webm", "추론 시간이 출원 시간으로 기록됐습니다.", "")
    )
    assert len(cases) == 28
    return cases


real = read_csv(v2 / "train.csv")
synth = read_csv(tts / "manifest_3voices.csv")
cases = evaluations()
assert len(real) == 36 and len(synth) == 90
assert all(digest(root / r["file"]) == r["sha256"] for r in real)
groups = {}
for r in synth:
    groups.setdefault(r["id"], []).append(r)
assert len(groups) == 30
for group in groups.values():
    assert len({r["voice"] for r in group}) == 3 and group[0]["voice"] == "Microsoft Heami"
    assert len({r["text"] for r in group}) == 1
hashes = {digest(tts / r["file"]) for r in synth} | {r["sha256"] for r in real}
assert len(hashes) == 126 and hashes.isdisjoint(digest(c[1]) for c in cases)
assert {normalize(r["text"]) for r in real + synth}.isdisjoint(normalize(c[2]) for c in cases)
assert torch.cuda.is_available()
processor = WhisperProcessor.from_pretrained(BASE, language="korean", task="transcribe")
encoder = WhisperForConditionalGeneration.from_pretrained(BASE).model.encoder.eval().cuda()
cache = {}


@torch.no_grad()
def encoded(path, seed=None):
    key = (path, seed)
    if key not in cache:
        waveform = audio(path)
        if seed is not None:
            waveform = augment(waveform, seed)
        features = processor.feature_extractor(waveform, sampling_rate=16000, return_tensors="pt")
        cache[key] = encoder(features.input_features.cuda()).last_hidden_state.cpu()
    return BaseModelOutput(last_hidden_state=cache[key].cuda())


def train(version):
    torch.manual_seed(42)
    model = WhisperForConditionalGeneration.from_pretrained(BASE).cuda()
    model.freeze_encoder()
    model.train()
    model.model.encoder.eval()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5)
    rng = random.Random(42)
    slots = [(root / r["file"], r["text"], None) for r in real] * 2
    extra = (real * 2) + random.Random(43).sample(real, 18)
    for i, row in enumerate(synth):
        selected = groups[row["id"]][0] if version == "V4" else row
        if version == "human162":
            slots.append((root / extra[i]["file"], extra[i]["text"], None))
        else:
            slots.append(
                (tts / selected["file"], selected["text"], 1000 + i if version == "V6" else None)
            )
    rng.shuffle(slots)
    history = []
    for step, (path, text, seed) in enumerate(slots, 1):
        labels = processor.tokenizer(text, return_tensors="pt").input_ids[:, 1:].cuda()
        opt.zero_grad(set_to_none=True)
        loss = model(encoder_outputs=encoded(path, seed), labels=labels).loss
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history.append(
            dict(step=step, file=path.name, sha256=digest(path), text=text, seed=seed, loss=loss.item())
        )
    assert len(history) == 72 + len(synth)
    save_csv(version + "_steps.csv", history)
    folder = dest / version
    model.save_pretrained(folder)
    processor.save_pretrained(folder)
    print(version, "trained", flush=True)


@torch.inference_mode()
def evaluate(version, folder):
    model = WhisperForConditionalGeneration.from_pretrained(folder).cuda().eval()
    model.generation_config.forced_decoder_ids = None
    data = []
    for group, path, ref, term in cases:
        ids = model.generate(
            encoder_outputs=encoded(path),
            language="ko",
            task="transcribe",
            num_beams=1,
            do_sample=False,
            max_new_tokens=300,
        )
        pred = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        aliases = {"RAG": ("래그", "RAG"), "QLoRA": ("큐로라", "QLoRA")}
        hit = (
            int(any(normalize(t) in normalize(pred) for t in aliases.get(term, (term,)))) if term else ""
        )
        data.append(
            dict(
                group=group,
                file=path.name,
                reference=ref,
                term=term,
                prediction=pred,
                hits=hit,
                errors=distance(normalize(ref), normalize(pred)),
                chars=len(normalize(ref)),
            )
        )
    save_csv(version + "_eval.csv", data)
    for group in ("terms", "pairs", "answers", "app"):
        subset = [r for r in data if r["group"] == group]
        print(
            version,
            group,
            sum(r["hits"] or 0 for r in subset),
            sum(r["errors"] for r in subset),
            sum(r["chars"] for r in subset),
            flush=True,
        )


if __name__ == "__main__":
    for version in ["V4", "V5", "V6", "human162"]:
        if not (dest / version / "preprocessor_config.json").exists():
            train(version)
    for name in ["V2", "V4", "V5", "V6", "human162"]:
        evaluate(name, v2 / "model" if name == "V2" else dest / name)
