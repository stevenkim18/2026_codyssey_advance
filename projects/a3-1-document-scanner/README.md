# A3-1. 문서 스캐너

- 과제 원문: [subjects/subject_a3-1.md](../../subjects/subject_a3-1.md)
- 진행 상태: 필수 요구사항, 웹캠(선택), 보너스 2(종횡비 자동 보정) 구현 완료 (보너스 1·3 제외)
- 분석 보고서: [reports/report.md](reports/report.md)

비스듬히 찍힌 문서 사진에서 문서 영역을 찾아 정면으로 펴고, 적응형 이진화로 스캔본을 만듭니다. OpenCV와 NumPy만 씁니다. 20장 테스트셋에서 성공률을 재고, 규칙 기반 접근이 어디서 왜 무너지는지 분석했습니다.

## 실행 방법

프로젝트 폴더(`projects/a3-1-document-scanner/`)에서 실행합니다. 테스트 이미지는 저장소에 없으므로, LMS의 `cv19_test_images.zip`을 `data/images/`에 풀어 주세요([data/README.md](data/README.md)).

```bash
uv run python main.py                              # 이미지 경로를 물어본 뒤 창 5개 + 트랙바
uv run python main.py --image img08                # 테스트셋 id로 바로 실행
uv run python main.py --image ~/Desktop/receipt.jpg
uv run python main.py --image img08 --no-gui       # 창 없이 단계별 이미지를 outputs/scans/img08/에 저장
uv run python main.py --image img08 --blur 7 --low 10 --high 30

uv run python main.py --mode webcam                # 웹캠: 실시간 검출, s 저장, q 종료 (--camera 1 로 다른 카메라)
uv run python main.py --mode eda                   # 히스토그램 EDA 그래프 (outputs/eda/)
uv run python main.py --mode evaluate              # 20장 평가 + 파라미터 그리드 + 규칙 실험 (약 30초, outputs/eval/)
uv run python main.py --mode evaluate --no-grid    # 그리드 없이 빠르게 (outputs/eval/quick/, 저장소 제외)
uv run python main.py --mode annotate --only img08 --redo   # 정답 꼭짓점 다시 찍기

uv run pytest -q                                   # 단위 테스트
```

### 스캐너 화면

| 창 | 내용 |
|---|---|
| 1 Original | 원본 |
| 2 Preprocessed | Grayscale + 가우시안 블러 |
| 3 Edges | Canny 엣지 |
| 4 Contours | 후보 윤곽선(초록), 선택된 사각형(빨강)과 꼭짓점 순서. 창 제목에 검출 결과와 실패 이유를 표시 |
| 5 Result | 투시 변환 + 적응형 이진화 결과 |
| Controls | 트랙바: Blur Kernel, Canny Low, Canny High, Block Size, Thresh C |

웹캠 모드는 프레임마다 문서 윤곽선을 빨간색으로 겹쳐 그리고, `s`를 누르면 그 프레임을 펴서 `outputs/scans/webcam/`에 저장합니다. macOS에서는 터미널 앱의 카메라 권한이 필요합니다(시스템 설정 → 개인정보 보호 및 보안 → 카메라). 실제 카메라로는 확인하지 못했고, 가짜 카메라로 단위 테스트만 했습니다.

키: `s` 저장(`outputs/scans/<이름>/scanned_<이름>.png`와 단계별 이미지), `q`/`ESC` 종료. 시작 파라미터는 교과서 값(블러 5, Canny 50/150)입니다. 테스트셋 전체에서는 블러 7, Canny 10/30이 가장 많이 맞혔습니다.

## 파이프라인

```
원본 ─ 긴 변 1000px로 축소 ─ Grayscale ─ GaussianBlur ─ Canny ─ 닫힘 연산 ─ findContours
     ─ 면적 ≥ 10% ─ approxPolyDP(둘레 2%) ─ 꼭짓점 4개 + 볼록 ─ 가장 큰 것
     ─ 꼭짓점 정렬(직접 구현) ─ 원본 해상도로 getPerspectiveTransform / warpPerspective ─ adaptiveThreshold ─ 저장
```

- **꼭짓점 정렬** (`src/geometry.py`): x+y가 최소/최대인 점이 좌상/우하, y−x가 최소/최대인 점이 우상/좌하입니다. 문서가 45° 근처로 돌아가 동점이 생기면, 무게중심 기준 각도로 시계 방향 정렬한 뒤 x+y가 가장 작은 점부터 시작합니다.
- **결과 크기 (보너스 2: 종횡비 자동 보정)**: 마주 보는 두 변 중 긴 쪽을 가로/세로로 씁니다.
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

## 폴더 구조

```
main.py               CLI (scan / webcam / evaluate / eda / annotate)
src/
  preprocess.py       축소, Grayscale, 블러, Canny
  contour.py          윤곽선 → 문서 사각형 (규칙 R1~R9)
  geometry.py         꼭짓점 정렬, 투시 변환
  postprocess.py      적응형 이진화
  pipeline.py         전체 파이프라인과 중간 결과, 시각화
  gui.py              창 5개와 트랙바
  webcam.py           웹캠 실시간 검출과 캡처 저장
  eda.py              히스토그램·경계 그래디언트 분석, 노출 실험
  evaluate.py         성공률, 파라미터 그리드, 규칙 실험, 실패 사례
  annotate.py         정답 꼭짓점 표시 도구
  io_utils.py         경로, 한글 경로 입출력, 메타데이터
data/                 metadata.csv, ground_truth.json (이미지는 저장소 제외)
notebooks/eda.ipynb   EDA 해석
outputs/eda/, eval/   그래프와 결과 표 (사진에서 나온 scans/, cases/는 저장소 제외)
reports/report.md     분석 보고서
tests/                단위 테스트 (합성 이미지 사용, 테스트 이미지 없이도 실행)
```

## 공부 기록

개인 공부 노트와 시도한 방법, 실패 원인, 배운 점은 [`studys/`](studys/)에 기록합니다.
