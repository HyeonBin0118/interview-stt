"""Keep InJoon and every third synthetic sentence out of training."""

from pathlib import Path
import torch
import train_compare as study
from transformers import WhisperForConditionalGeneration

study.dest = study.dest / "holdout"
study.dest.mkdir(exist_ok=True)
test = [r for r in study.synth if int(r["id"][1:]) % 3 == 0]
available = [r for r in study.synth if int(r["id"][1:]) % 3 and "InJoon" not in r["voice"]]
heami = [r for r in available if r["voice"] == "Microsoft Heami"]
sunhi = [r for r in available if "SunHi" in r["voice"]]
assert len(test) == 30 and len(heami) == len(sunhi) == 20
study.synth = heami + sunhi + [r if i % 2 else sunhi[i] for i, r in enumerate(heami)]
assert len({r["id"] for r in test} & {r["id"] for r in study.synth}) == 0
for name in ("V4", "two_voices"):
    if not (study.dest / name / "preprocessor_config.json").exists():
        study.train(name)


@torch.inference_mode()
def evaluate():
    results = []
    for name in ("V2", "V4", "two_voices"):
        folder = study.v2 / "model" if name == "V2" else study.dest / name
        model = WhisperForConditionalGeneration.from_pretrained(folder).cuda().eval()
        model.generation_config.forced_decoder_ids = None
        for r in test:
            ids = model.generate(
                encoder_outputs=study.encoded(study.tts / r["file"]),
                language="ko",
                task="transcribe",
                max_new_tokens=120,
                num_beams=1,
                do_sample=False,
            )
            text = study.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            ref = study.normalize(r["text"])
            results.append(
                dict(
                    model=name,
                    voice=r["voice"],
                    file=r["file"],
                    reference=r["text"],
                    prediction=text,
                    errors=study.distance(ref, study.normalize(text)),
                    chars=len(ref),
                )
            )
        for voice in sorted({r["voice"] for r in test}):
            subset = [r for r in results if r["model"] == name and r["voice"] == voice]
            print(
                name,
                voice,
                sum(r["errors"] for r in subset),
                sum(r["chars"] for r in subset),
                flush=True,
            )
        del model
    study.save_csv("voice_eval.csv", results)


evaluate()
