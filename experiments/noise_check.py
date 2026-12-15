"""Apply identical 15 dB white noise to the five human interview answers."""

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration
from train_compare import audio, cases, dest, distance, normalize, processor, save_csv, v2


def test():
    samples = []
    rng = np.random.default_rng(20261214)
    for group, path, ref, _ in cases:
        if group != "answers":
            continue
        signal = audio(path)
        noise = rng.standard_normal(len(signal)).astype("float32")
        noise *= np.linalg.norm(signal) / np.linalg.norm(noise) / 10 ** (15 / 20)
        mixed = signal + noise
        mixed /= max(1, np.max(np.abs(mixed)))
        features = processor.feature_extractor(mixed, sampling_rate=16000, return_tensors="pt")
        samples.append((path.name, ref, features.input_features.cuda()))
    results = []
    for name in ("V2", "V4", "V5", "V6", "human162"):
        folder = v2 / "model" if name == "V2" else dest / name
        model = WhisperForConditionalGeneration.from_pretrained(folder).cuda().eval()
        model.generation_config.forced_decoder_ids = None
        for file, ref, features in samples:
            tokens = model.generate(
                input_features=features,
                language="ko",
                task="transcribe",
                num_beams=1,
                do_sample=False,
                max_new_tokens=300,
            )
            pred = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
            results.append(
                dict(
                    model=name,
                    file=file,
                    reference=ref,
                    prediction=pred,
                    errors=distance(normalize(ref), normalize(pred)),
                    chars=len(normalize(ref)),
                )
            )
        print(name, sum(r["errors"] for r in results if r["model"] == name), flush=True)
        del model
    save_csv("noise15.csv", results)


if __name__ == "__main__":
    test()
