"""Windows Korean TTS development set. No network calls."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import winsound

import soundfile as sf

DATA = """추론|추론|모델의 추론 시간을 비교했습니다.|실시간 추론이 가능한가요?|서버에서 추론 결과를 받았습니다.
정제|정제|학습 전에 이미지를 정제했습니다.|데이터 정제 과정에서 중복을 제거했습니다.|수집한 문장을 어떻게 정제하셨나요?
캐시 만료|캐시 만료|캐시 만료 시간을 한 시간으로 설정했습니다.|캐시 만료 직후에 요청이 몰렸습니다.|캐시 만료 정책을 바꾼 이유가 무엇인가요?
PostgreSQL|포스트그레스|포스트그레스에 면접 기록을 저장했습니다.|포스트그레스를 선택한 이유는 무엇인가요?|조회 결과를 포스트그레스에서 가져왔습니다.
Redis|레디스|레디스에 분석 결과를 저장했습니다.|세션 관리에 레디스를 사용했습니다.|레디스의 장점을 설명해 주세요.
FastAPI|패스트에이피아이|패스트에이피아이로 서버를 만들었습니다.|패스트에이피아이에서 요청을 검증했습니다.|패스트에이피아이의 의존성 주입을 설명해 주세요.
Uvicorn|유비콘|유비콘으로 앱을 실행했습니다.|서버를 배포할 때 유비콘을 사용했습니다.|유비콘의 워커 수를 조정했습니다.
SQL|에스큐엘|에스큐엘로 데이터를 조회했습니다.|복잡한 에스큐엘을 어떻게 개선했나요?|두 테이블을 연결하는 에스큐엘을 작성했습니다.
N+1|엔 플러스 원|엔 플러스 원 문제가 발생했습니다.|목록 조회에서 엔 플러스 원을 발견했습니다.|엔 플러스 원 문제를 어떻게 해결했나요?
LoRA|로라|로라로 모델을 학습했습니다.|로라의 랭크를 바꿨습니다.|기존 모델에 로라를 적용했습니다.
QLoRA|큐로라|큐로라로 모델을 학습했습니다.|큐로라를 선택한 이유는 무엇인가요?|메모리 사용량을 줄이려고 큐로라를 적용했습니다.
라벨링|라벨링|보행 영상을 직접 라벨링했습니다.|라벨링 기준을 팀원과 정했습니다.|이미지 라벨링 과정에서 오류를 찾았습니다.
비동기|비동기|요청을 비동기로 처리했습니다.|비동기 작업에 실패하면 어떻게 하나요?|답변 평가는 비동기 방식으로 진행합니다.
파인튜닝|파인튜닝|파인튜닝 전후의 성능을 비교했습니다.|코드 생성을 위해 파인튜닝했습니다.|파인튜닝에 사용한 데이터는 몇 개인가요?
Docker|도커|도커로 개발 환경을 구성했습니다.|서버에서 도커를 실행했습니다.|도커 이미지를 다시 빌드했습니다.
Kubernetes|쿠버네티스|쿠버네티스에서 서비스를 배포했습니다.|쿠버네티스를 사용하는 이유는 무엇인가요?|운영 환경에 쿠버네티스를 도입했습니다.
Celery|셀러리|셀러리로 작업을 분리했습니다.|작업 대기열에 셀러리를 사용했습니다.|셀러리 워커가 중단되면 어떻게 되나요?
SQLAlchemy|에스큐엘알케미|에스큐엘알케미로 테이블을 정의했습니다.|데이터를 조회할 때 에스큐엘알케미를 사용했습니다.|에스큐엘알케미의 세션을 관리했습니다.
Alembic|알렘빅|알렘빅으로 데이터베이스 구조를 변경했습니다.|버전 관리에 알렘빅을 사용했습니다.|알렘빅의 변경 이력을 확인했습니다.
RAG|래그|래그를 적용해 문서를 검색했습니다.|사내 문서에 래그를 적용했습니다.|래그의 검색 성능을 평가했습니다.
임베딩|임베딩|임베딩 모델을 교체했습니다.|문서의 임베딩 벡터를 저장했습니다.|질문을 임베딩한 뒤 문서를 찾았습니다.
토큰|토큰|입력 토큰 수를 줄였습니다.|토큰 제한을 넘으면 어떻게 하나요?|응답에서 사용한 토큰을 계산했습니다.
양자화|양자화|모델을 양자화했습니다.|양자화 이후 정확도를 측정했습니다.|메모리 절약을 위해 양자화를 적용했습니다.
과적합|과적합|과적합을 어떻게 확인했나요?|학습 도중 과적합이 발생했습니다.|데이터를 늘려 과적합을 줄였습니다.
인덱스|인덱스|인덱스를 추가했습니다.|조회 조건에 맞는 인덱스를 만들었습니다.|복합 인덱스의 순서를 바꿨습니다.
트랜잭션|트랜잭션|트랜잭션을 짧게 유지했습니다.|두 작업을 하나의 트랜잭션으로 묶었습니다.|트랜잭션이 실패한 경우를 확인했습니다.
동시성|동시성|동시성 문제를 재현했습니다.|여러 요청의 동시성을 제어했습니다.|데이터 저장 시 동시성을 어떻게 관리했나요?
지연 시간|지연 시간|응답 지연 시간을 측정했습니다.|지연 시간이 길어지는 원인을 찾았습니다.|사용자가 느끼는 지연 시간을 줄였습니다.
재현율|재현율|재현율이 낮아진 원인을 분석했습니다.|정밀도와 재현율을 비교했습니다.|탐지 기준을 바꾸고 재현율을 측정했습니다.
정밀도|정밀도|정밀도를 기준으로 모델을 비교했습니다.|객체 탐지의 정밀도가 개선됐습니다.|검증 데이터에서 정밀도를 계산했습니다."""
ENGINE = r"""
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$synthType = [Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$streamType = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$voice = $synthType::AllVoices | Where-Object Language -eq 'ko-KR' | Select-Object -First 1
if (!$voice) { throw "Install a Korean Windows speech voice." }
$synth.Voice = $voice
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation' + [char]96 + '1'
} | Select-Object -First 1
foreach ($row in (Import-Csv -Encoding UTF8 $env:STT_MANIFEST)) {
    $path = Join-Path $env:STT_DEST $row.file
    if (Test-Path -LiteralPath $path) { continue }
    $operation = $synth.SynthesizeTextToStreamAsync($row.text)
    $speech = $asTask.MakeGenericMethod($streamType).Invoke($null, @($operation)).GetAwaiter().GetResult()
    $source = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($speech)
    $target = [IO.File]::Create($path + '.part')
    try { $source.CopyTo($target) }
    finally { $target.Dispose(); $source.Dispose(); $speech.Dispose() }
    [IO.File]::Move($path + '.part', $path)
}
$synth.Dispose()
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["preview", "all"])
    parser.add_argument("--silent", action="store_true")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent / "runs" / "tts_dev"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for index, line in enumerate(DATA.strip().splitlines(), 1):
        term, spoken, *sentences = line.split("|")
        if len(sentences) != 3 or any(spoken not in s for s in sentences):
            raise ValueError(term)
        for number, text in enumerate(sentences, 1):
            digest = hashlib.sha256(text.encode()).hexdigest()[:10]
            filename = f"t{index:02}_{number}_{digest}.wav"
            rows.append(dict(term=term, spoken=spoken, text=text, file=filename))
    if len({r["term"] for r in rows}) != 30 or len({r["text"] for r in rows}) != 90:
        raise ValueError("대본 중복 확인 필요")
    if args.mode == "preview":
        rows = rows[:9:3]
    manifest = folder / (args.mode + ".csv")
    with manifest.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    env = dict(os.environ, STT_MANIFEST=str(manifest), STT_DEST=str(folder))
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ENGINE],
                   env=env, check=True)
    for row in rows:
        path = folder / row["file"]
        info = sf.info(path)
        if info.duration <= 0 or info.duration > 30 or info.channels != 1:
            raise ValueError(path)
        if args.mode == "preview":
            print(row["text"], flush=True)
            if not args.silent:
                winsound.PlaySound(str(path), winsound.SND_FILENAME)
    print(f"{len(rows)}개 확인 완료: {manifest}")


if __name__ == "__main__":
    main()
