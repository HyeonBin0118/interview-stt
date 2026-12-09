"""Screen synthetic interview utterances for possible terminology errors."""
import argparse
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path
import soundfile as sf

ROOT = Path(__file__).resolve().parent / "runs" / "tts_dev"


def match(row, text):
    # Keep plus signs: N+1 and N1 are distinct.
    variants = [row["term"], row["spoken"]]
    if row["term"] == "PostgreSQL":
        variants.append("Postgres")
    if row["term"] == "FastAPI":
        variants.append("패스트 API")
    if row["term"] == "N+1":
        variants.extend(["N-plus 1", "N-plus 원"])
        variants.extend(["N 플러스 원", "엔 플러스 1", "N 플러스 1"])
    compact = re.sub(r"\s+", "", text.casefold())
    if row["term"] == "LoRA":
        compact = re.sub("큐로라|qlora|큐lora|q로라", "", compact)
    return any(re.sub(r"\s+", "", name.casefold()) in compact for name in variants)


def local_model():
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained("openai/whisper-base")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base").to(device).eval()
    model.generation_config.forced_decoder_ids = None

    @torch.inference_mode()
    def decode(path):
        audio, rate = sf.read(path, dtype="float32")
        features = processor.feature_extractor(audio, sampling_rate=rate, return_tensors="pt")
        ids = model.generate(features.input_features.to(device), language="ko", task="transcribe",
                             num_beams=1, do_sample=False, max_new_tokens=120)
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
    return decode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["local", "api"])
    args = parser.parse_args()
    with (ROOT / "all.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cache = ROOT / args.mode
    cache.mkdir(exist_ok=True)
    if args.mode == "api":
        from compare_whisper import transcribe
    decode = None
    errors = Counter()
    for i, row in enumerate(rows, 1):
        path = ROOT / row["file"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if args.mode == "api":
            prediction = transcribe(path, cache / (digest + ".json"))
        else:
            saved = cache / (digest + ".txt")
            if not saved.exists():
                if decode is None:
                    decode = local_model()
                temp = saved.with_suffix(".tmp")
                temp.write_text(decode(path), encoding="utf-8")
                temp.replace(saved)
            prediction = saved.read_text(encoding="utf-8")
        row["prediction"] = prediction
        hit = match(row, prediction)
        row["status"] = "표기 일치" if hit else "검토"
        if not hit:
            errors[row["term"]] += 1
        if i % 10 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    output = ROOT / (args.mode + "_review.csv")
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["status"]))
    print(args.mode, "검토 후보", sum(errors.values()), "/", len(rows))
    for term, count in errors.most_common():
        print(term, count)
    print(output)


if __name__ == "__main__":
    main()
