# A3-1. 문서 스캐너

- 과제 원문: [subjects/subject_a3-1.md](../../subjects/subject_a3-1.md)
- 진행 상태: 필수 요구사항, 웹캠(선택), 보너스 2(종횡비 자동 보정) 구현 완료 (보너스 1·3 제외)
- 분석 보고서: [reports/report.md](reports/report.md)

비스듬히 찍힌 문서 사진에서 문서 영역을 찾아 정면으로 펴고, 적응형 이진화로 스캔본을 만듭니다. OpenCV와 NumPy만 씁니다. 20장 테스트셋에서 성공률을 재고, 규칙 기반 접근이 어디서 왜 무너지는지 분석했습니다.

## 실행 방법

프로젝트 폴더(`projects/a3-1-document-scanner/`)에서 실행합니다. 테스트 이미지는 저장소에 없으므로, LMS의 `cv19_test_images.zip`을 `data/images/`에 풀어 주세요([data/README.md](data/README.md)).

### 1) 이미지 스캔 모드 (`--mode scan`, 기본값)

```bash
uv run python main.py                                          # 실행 후 이미지 경로(또는 테스트셋 ID) 입력
uv run python main.py --image data/images/img08.jpg            # 파일 경로 직접 지정
uv run python main.py --image img08                            # 테스트셋 ID로 간편 실행
uv run python main.py --image ~/Desktop/receipt.jpg            # 외부 사진 스캔
uv run python main.py --image img08 --no-gui                   # GUI 없이 outputs/scans/img08/에 저장
uv run python main.py --image img08 --blur 7 --low 10 --high 30  # 실험 최적 파라미터로 실행
```

### 2) 웹캠 실시간 스캔 모드 (`--mode webcam`)

```bash
uv run python main.py --mode webcam                            # 기본 카메라(0번) 실행: s 저장, q 종료
uv run python main.py --mode webcam --camera 1                 # 외장 카메라 지정
```

### 3) EDA · 정량 평가 · 정답 라벨링 · 테스트

```bash
uv run python main.py --mode eda                               # 히스토그램 EDA 그래프 (outputs/eda/)
uv run python main.py --mode evaluate                          # 20장 평가 + 204개 파라미터 그리드 + 규칙 실험 (약 30초)
uv run python main.py --mode evaluate --no-grid                # 그리드 없이 빠르게 평가 (outputs/eval/quick/)
uv run python main.py --mode annotate --only img08 --redo      # 정답 꼭짓점 다시 찍기
uv run pytest -q                                               # 단위 테스트
```

### 스캐너 화면과 트랙바

| 창 | 파이프라인 단계 | 표시 내용 |
|---|---|---|
| `1 Original` | 입력 | 원본 이미지 |
| `2 Preprocessed` | 전처리 | Grayscale + 가우시안 블러 결과 |
| `3 Edges` | 엣지 검출 | Canny 이력 임계값 엣지 맵 |
| `4 Contours` | 윤곽선 추출 | 후보 윤곽선(초록), 선택된 사각형(빨강)과 꼭짓점 순서. 창 제목에 검출 결과/실패 사유 표시 |
| `5 Result` | 변환·후처리 | 투시 변환 + 적응형 이진화 결과. 미검출 시 안내 패널, `s` 저장 시 하단 배너와 창 제목에 저장 경로 표시 |
| `Controls` | 실시간 조절 | 파라미터 5종 트랙바 (값 변경 시 자동 재검출) |

| 트랙바 (`Params` 필드) | 기본값(교과서) | 실험 최적값 | 권장 범위 | 조절 시 영향 |
|---|---:|---:|---|---|
| `Blur Kernel` (`blur_ksize`) | 5 | 7 | 3 ~ 11 (홀수) | 클수록 배경 질감·노이즈가 줄지만, 너무 크면 얇은 문서 경계도 흐려짐 |
| `Canny Low` (`canny_low`) | 50 | 10 | 10 ~ 100 | 낮출수록 약한 엣지가 강한 엣지에 잘 이어지지만 배경 노이즈도 함께 연결됨 |
| `Canny High` (`canny_high`) | 150 | 30 | 30 ~ 200 | 높일수록 뚜렷한 경계만 남음 (`low:high ≈ 1:2 ~ 1:3` 권장) |
| `Block Size` (`block_size`) | 31 | 31 | 15 ~ 51 (홀수) | 적응형 이진화 국소 영역 크기. 작으면 그림자에 강하나 굵은 글씨 속이 비고, 크면 그림자 경계가 줄로 남음 |
| `Thresh C` (`thresh_c`) | 10 | 10 | 5 ~ 15 | 지역 평균에서 빼는 상수. 클수록 배경 잡티가 줄고 글씨가 얇아짐 |

웹캠 모드는 프레임마다 문서 윤곽선을 빨간색으로 겹쳐 그리고, `s`를 누르면 그 프레임을 펴서 `outputs/scans/webcam/`에 저장합니다. macOS에서는 터미널 앱의 카메라 권한이 필요합니다(시스템 설정 → 개인정보 보호 및 보안 → 카메라). 실제 카메라로는 확인하지 못했고, 가짜 카메라로 단위 테스트만 했습니다.

단축키: `s` 저장(`outputs/scans/<이름>/scanned_<이름>.png`와 단계별 이미지 6개, 터미널 및 `5 Result` 창에 저장 알림 표시), `q`/`ESC` 종료.

## 파이프라인과 핵심 원리

```
원본 ─ 긴 변 1000px로 축소 ─ Grayscale ─ GaussianBlur ─ Canny ─ 닫힘 연산 ─ findContours
     ─ 면적 ≥ 10% ─ approxPolyDP(둘레 2%) ─ 꼭짓점 4개 + 볼록 ─ 가장 큰 것
     ─ 꼭짓점 정렬(직접 구현) ─ 원본 해상도로 getPerspectiveTransform / warpPerspective ─ adaptiveThreshold ─ 저장
```

### 1) 이미지 배열과 NumPy 채널 인덱싱 (`src/preprocess.py`)

OpenCV 컬러 이미지는 `(H, W, 3)` 형태의 3차원 `uint8` NumPy 배열(채널 순서 **B-G-R**)입니다.

```python
b = img[:, :, 0]            # Blue 채널 (H, W) — split_bgr(img)
g = img[:, :, 1]            # Green 채널 (H, W)
r = img[:, :, 2]            # Red 채널 (H, W)
rgb = img[:, :, ::-1]       # 채널 축 역순 슬라이싱으로 BGR → RGB — bgr_to_rgb(img)
roi = img[y1:y2, x1:x2]     # 2차원 공간 슬라이싱으로 관심 영역 추출 — crop_roi(...)
```

`to_gray(img)`는 `(H, W, 3)` BGR 배열에 휘도 가중합(`0.114*B + 0.587*G + 0.299*R`)을 적용해 `(H, W)` 2차원 밝기 배열로 변환합니다.

### 2) Canny `low` / `high` 임계값과 이력 연결 (`src/preprocess.py`)

Canny는 Sobel 그래디언트 크기 `G`와 비최대 억제(NMS)를 거친 뒤, **이력 임계값(Hysteresis Thresholding)**으로 화소를 3구간으로 나눕니다.

| 구간 | 분류 | 처리 방식 |
|---|---|---|
| `G >= high` | **강한 엣지 (Strong Edge)** | 확실한 경계로 보고 무조건 엣지로 확정 |
| `low <= G < high` | **약한 엣지 (Weak Edge)** | 단독으로는 버리되, **강한 엣지와 8방향으로 연결**되어 있을 때만 엣지로 살림 (**이력 연결**) |
| `G < low` | **비엣지 (노이즈)** | 제거 |

- `high`는 "확실한 문서 경계만 남기는 기준", `low`는 "강한 경계에서 이어진 약한 경계를 어디까지 살릴지 정하는 기준"입니다.
- `low`를 낮추면 끊긴 문서 변이 이어져 닫힌 사각형이 되기 쉬워지지만, 그림자 경계나 배경 질감까지 함께 연결되는 트레이드오프가 생깁니다.

### 3) 꼭짓점 정렬과 호모그래피 투시 변환 (`src/geometry.py`)

- **꼭짓점 정렬 (직접 구현)**: `x+y` 최소/최대가 좌상/우하, `y−x` 최소/최대가 우상/좌하입니다. 문서가 45° 근처로 돌아가면 동점이 생깁니다. 예를 들어 `[(100, 0), (200, 100), (100, 200), (0, 100)]`에서는 `x+y = [100, 300, 300, 100]`, `y-x = [-100, -100, 100, 100]`으로 두 점이 같은 최소·최댓값을 가져 `argmin`/`argmax`가 중복 인덱스를 고릅니다. 이때 `order_points_sum_diff`가 `None`을 반환하고, 무게중심 기준 `atan2` 각도로 시계 방향 정렬하는 `order_points_angle`로 자동 전환합니다.
- **결과 크기 (보너스 2: 종횡비 자동 보정)**: 정렬된 사각형의 마주 보는 두 변 중 긴 쪽을 결과 이미지의 가로(`w`)·세로(`h`)로 결정합니다.
- **호모그래피와 워핑 관계**:

```
원본 사각형 (정렬된 4점: TL, TR, BR, BL)          목표 직사각형 (w × h)
      TL ────────── TR                           (0,0) ─────────── (w-1,0)
     /                \    getPerspectiveTransform  │                 │
    /                  \   ───▶ 3×3 호모그래피 H ───▶ │  warpPerspective │
   /                    \      (dst ~ H @ src)      │  (역매핑·보간)    │
  BL ────────────────── BR                       (0,h-1) ───────── (w-1,h-1)
```

- **추가 규칙** R6~R9(auto Canny, 테두리 선, 볼록 껍질, 화면 전체)는 "규칙을 더하면 해결되는가" 실험용이고 기본은 꺼져 있습니다(`Params` 참고).

## 결과

성공 기준: 꼭짓점 평균 오차 ≤ 이미지 대각선의 2.5%. 정답 꼭짓점은 `data/ground_truth.json`.

| 조건 | 테스트 수 | 교과서 (5, 50/150) | 그리드 최적 단일 (7, 10/30) |
|---|---|---|---|
| 단순 배경 + 정면 | 5 | 4 | 4 |
| 그림자 있음 | 5 | 0 | 0 |
| 강한 기울어짐 | 5 | 0 | 1 |
| 복잡한 배경 | 5 | 0 | 1 |
| **전체** | **20** | **4 (20%)** | **6 (30%)** |

- 204개 파라미터 조합 중 어느 하나도 6장을 넘지 못했습니다. 이미지마다 최적 조합을 따로 골라도 8장이고, 12장은 어떤 조합으로도 실패했습니다.
- 그림자 사진도 정답 꼭짓점으로 펴면 적응형 이진화가 그림자를 지웁니다(img07 검은 화소: Otsu 47% → 적응형 block 31에서 8%). 실패는 검출 단계에서 일어납니다.
- 규칙 4개를 더해도 6 → 1~7을 오갔고, 모두 켜면 4장으로 떨어졌습니다.

자세한 분석은 [보고서](reports/report.md), EDA 해석은 [notebooks/eda.ipynb](notebooks/eda.ipynb)에 있습니다.

## 폴더 구조와 모듈별 책임

| 경로 | 핵심 함수 / 진입점 | 책임 |
|---|---|---|
| `main.py` | `main()` | CLI 모드 분기(`scan` / `webcam` / `evaluate` / `eda` / `annotate`) |
| `src/preprocess.py` | `split_bgr`, `bgr_to_rgb`, `crop_roi`, `resize_max_side`, `to_gray`, `gaussian_blur`, `canny` | 축소, NumPy 채널 조작, Grayscale, 가우시안 블러, Canny 이력 엣지 검출 |
| `src/contour.py` | `find_document_quad` | 닫힘 연산, 윤곽선 면적 필터링, `approxPolyDP` 사각형 추출 및 규칙 R1~R9 |
| `src/geometry.py` | `order_points`, `output_size`, `perspective_matrix`, `warp_document` | 4점 정렬(합/차 + 각도 폴백), 종횡비 자동 크기 계산, 호모그래피·투시 변환 |
| `src/postprocess.py` | `binarize` | 적응형 이진화(`cv2.adaptiveThreshold`)로 그림자 완화 스캔본 생성 |
| `src/pipeline.py` | `Params`, `scan`, `draw_contours` | 파라미터 설정 객체 관리, 전체 파이프라인 실행, 검출 시각화 |
| `src/gui.py` | `run_gui`, `stage_images`, `save_steps`, `overlay_status` | 5개 단계 창 + 트랙바 실시간 조절 및 저장 완료 UI 알림 |
| `src/webcam.py` | `run_webcam` | 웹캠 실시간 프레임 검출 및 캡처 저장 |
| `src/eda.py` | `run_eda` | 히스토그램·경계 그래디언트 분석, 노출 실험, 그림자 이진화 비교 |
| `src/evaluate.py` | `run_evaluate` | 20장 성공률, 204개 파라미터 그리드, 규칙 절제 실험, 실패 사례 생성 |
| `src/annotate.py` | `run_annotate` | 정답 꼭짓점 수동 표시 도구 |
| `src/io_utils.py` | `imread`, `imwrite`, `resolve_image_path` | 경로 해석, 한글 경로 입출력, 메타데이터 로드 |

- 기타 폴더: `data/` (`metadata.csv`, `ground_truth.json`), `notebooks/eda.ipynb`, `outputs/eda/`, `outputs/eval/`, `reports/report.md`, `tests/` (합성 이미지 단위 테스트)

### 새 조건 대응 시 수정 지점 (개발 가이드)

- **새 전처리·필터 추가**: `src/preprocess.py`에 함수 추가 → `src/pipeline.py`의 `Params`와 `scan()`에 연결
- **새 검출 규칙/후보 필터 실험**: `src/contour.py`에 규칙 분기 추가 → `src/evaluate.py`의 `RULES`에 등록해 회귀 검증
- **트랙바·GUI 표시 확장**: `src/gui.py`의 `TRACKBARS` 또는 `stage_images()` 수정
- **CLI 모드·옵션 추가**: `main.py`의 `argparse` 인자와 분기 함수 추가

## 공부 기록

개인 공부 노트와 시도한 방법, 실패 원인, 배운 점은 [`studys/`](studys/)에 기록합니다.
