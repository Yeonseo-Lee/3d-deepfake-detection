# 3D Deepfake Detection

FF++, Celeb-DF, DeeperForensics를 이용한 재구축 실험의 **소스 코드 공개용** 패키지입니다.
EXP-001~015의 고유 비교 조건 22개와 최종 파이프라인의 학습·평가·추론 코드를 포함합니다.
기존 이동용 패키지에서 모델 계산, 전처리, Loss, 학습 설정을 변경하지 않았습니다.

**이 저장소만 내려받으면 과거 모델의 추론이나 고정 Split 학습을 바로 실행할 수는 없습니다.**
체크포인트, 원본 데이터, 고정 Split/Pair 표, 과거 실행 기록은 공개 소스에서 제외했습니다.
보유한 비공개 이동용 패키지에서 필요한 자산을 복원해야 합니다. 새 데이터에 맞춘 Split을 자동 생성하지 않습니다.

## 설치와 코드 검사

Linux x86_64 / Python 3.10.19 / PyTorch 2.7.0+cu128 / timm 1.0.26 환경입니다.

```bash
conda env create --prefix /workspace/envs/fd2net-detection --file environments/detection.yaml
conda activate /workspace/envs/fd2net-detection
python check_source.py
python manage.py list
```

`requirements.txt`는 같은 탐지 환경의 고정 버전 목록입니다. CUDA에 맞는 NVIDIA 드라이버는 별도로 필요합니다.
환경 정의의 구문·의존성 및 현재 서버의 기본 연산은 검사했으며, 다른 컴퓨터에서 전체 설치는 검증하지 않았습니다.

## 비공개 자산 복원

이미 보유한 `detection_portable_all_experiments.zip`을 저장소 밖에 압축 해제한 뒤 실행합니다.
압축 파일이나 그 전체 내용을 GitHub 저장소에 넣지 않습니다.

```bash
python prepare_private_assets.py --from-portable /path/to/detection_portable --include-checkpoints --dry-run
python prepare_private_assets.py --from-portable /path/to/detection_portable --include-checkpoints
python manage.py check --checkpoints
```

복원기는 필요한 파일만 해시로 확인해 복사하고, 내용이 다른 기존 파일은 덮어쓰지 않습니다.
복원한 자산은 `.gitignore`에서 제외됩니다. `--include-checkpoints`를 생략하면 Split 등 메타데이터만 복원합니다.
신규 학습에는 ImageNet 초기 가중치도 필요하므로 위 명령처럼 가중치를 함께 복원하세요.
RGB/UV/Error Map 원본 데이터는 별도로 준비하고 기존 폴더 구조를 유지합니다.

## 실행 예시

```bash
python manage.py infer FINAL --rgb /path/crop.png --error /path/error_map.png --device cuda:0
python manage.py preflight all --data-root /path/to/data --run experiments/check-001 --device cuda:0
python manage.py train EXP-002 --data-root /path/to/data --run experiments/exp002-001 --device cuda:0 --no-test
python manage.py train all --data-root /path/to/data --run experiments/retrain-all-001 --device cuda:0
```

`train all`은 비교 모델 학습과 모델 선택 후 Test 평가까지 수행합니다.
FINAL은 기존 Train+Validation을 합쳐 고정 30 Epoch 학습합니다.
검증용으로 Test를 사용하지 않으려면 개별 비교 모델 학습에 `--no-test`를 사용합니다.
출력은 새 `experiments/<run>/`에 저장되며 Git 추적에서 제외됩니다.

## 보존한 실험 조건

- Seed 42, 고정 Split: Train 3,050 / Validation 1,526 / Test 508장.
- 비교 실험: batch 8, AdamW, lr 1e-4, weight decay 1e-4, cosine, 최대 30 Epoch,
  patience 7, FP32, 증강 없음, Validation ROC-AUC로 Best 선택.
- EXP-001과 RGB-only: CE. EXP-002: `0.5 × CE + 0.5 × Attention L1`.
- FINAL: RGB Query cross gate, concat 제거, residual, RGB Target=Crop 차이,
  Error Target=Original UV 차이, `CE + 0.5 × Attention L1`.
- 여러 GPU/드라이버에서 전체 학습 결과가 동일하다는 보장은 하지 않습니다.

## GitHub 업로드 범위

이 `detection_github` 폴더의 공개 파일만 사용합니다. 원래 `/workspace/detection` 전체는 업로드 대상이 아닙니다.
소스, 설정, 실험 정의, 환경 YAML과 이 안내를 포함하고, 다음은 제외합니다.

- 데이터 이미지/영상, 얼굴·UV·Attention 시각화와 원본 첨부파일
- 학습·사전학습 가중치, 설치 wheel, 가상환경과 캐시, 전체 이동용 ZIP
- 영상/프레임 ID가 포함된 Split/Pair 표와 샘플별 예측
- 실행 로그, Codex 대화 기록, 백업, 과거 문서 및 개인 실행 경로 목록
- `.env`, 인증 파일, 개인 키, 쿠키

`locks/` 및 설정에 남은 `/workspace/data`, `/opt/conda` 등은 고정 실험 계약/빌드 출처의 기록입니다.
바이트와 해시를 보존했습니다. 데이터 접근은 `--data-root`로 변환하며 기존 서버 경로를 실제로 요구하지 않습니다.
모델 실행 방식은 기존 이동용 패키지와 동일합니다. `scripts/train_*.py` 등의 과거 실행기 경로는 실험 정의의 참고 항목입니다.

새 파일을 추가하거나 비공개 자산을 복원한 뒤에는 항상 `git status`와 실제 commit 대상 목록을 확인하세요.
`.gitignore`는 이미 추적된 파일을 삭제하거나 과거 커밋 기록을 정리하는 기능이 아닙니다.
이 프로젝트의 배포 라이선스는 아직 지정하지 않았고 임의로 추가하지 않았습니다.
