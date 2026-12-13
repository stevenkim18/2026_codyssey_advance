# 부록 C. 자주 만나는 에러와 해결법

> A3-1 문서 스캐너를 구현하고 실행하면서 가장 자주 마주치는 에러 10가지를 증상 → 원인 → 해결 순서로 정리했습니다.

---

### 1. `AttributeError: 'NoneType' object has no attribute 'shape'` (한글 경로 이미지 읽기 실패)
- **원인:** `cv2.imread("data/images/대리석 위 영수증.png")`가 한글 경로를 못 읽거나 파일 경로가 틀렸는데, 예외를 던지지 않고 `None`을 반환해서 다음 줄에서 터집니다.
- **해결:** `cv2.imread` 대신 `src/io_utils.py`의 `imread()`(`np.fromfile` + `cv2.imdecode`)를 쓰고, `img is None`이면 즉시 `FileNotFoundError`를 발생시킵니다. 터미널에서 드래그 앤 드롭한 경로라면 `clean_path()`로 따옴표와 `\ `를 제거합니다.

### 2. Matplotlib에 띄운 이미지 색이 파랗게/이상하게 보임
- **원인:** OpenCV는 **BGR**, Matplotlib은 **RGB** 순서로 채널을 해석합니다.
- **해결:** `plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))` 또는 `plt.imshow(img[:, :, ::-1])`로 변환해서 출력합니다. 흑백(2차원) 이미지는 `cmap="gray"`를 지정합니다.

### 3. 이미지 밝기를 조절했는데 밝은 부분이 갑자기 까맣게 변함 (`uint8` 오버플로우)
- **원인:** `uint8` 배열에 `img + 50`을 하면 `220 + 50 = 14`(270 % 256)로 돌아갑니다.
- **해결:** `np.clip(img.astype(np.float32) + 50, 0, 255).astype(np.uint8)`처럼 `float32`에서 연산하고 `0~255`로 클램핑합니다.

### 4. `cv2.error: (-215:Assertion failed) ksize.width > 0 && ksize.width % 2 == 1`
- **원인:** `cv2.GaussianBlur` 커널 크기나 `cv2.adaptiveThreshold`의 `blockSize`에 **짝수**(예: 4, 30) 또는 **0 이하** 값을 넣었습니다. 특히 GUI 트랙바를 드래그하면 짝수 값이 수시로 들어옵니다.
- **해결:** 블러 커널은 `odd_kernel(k)`(1 이상 홀수), 적응형 이진화 블록 크기는 `max(3, odd_kernel(b))`(3 이상 홀수)로 보정한 뒤 OpenCV에 넘깁니다.

### 5. `cv2.error: (-215:Assertion failed) src.checkVector(2, CV_32F) == 4` (`getPerspectiveTransform`)
- **원인:** `cv2.getPerspectiveTransform(src, dst)`는 `float64`가 아니라 **`np.float32`** 타입의 `(4, 2)` 배열을 요구합니다.
- **해결:** 호출 직전에 `np.float32(quad)`로 변환해 넘깁니다.

### 6. 투시 변환 결과가 나비넥타이처럼 꼬이거나 90° 뒤집힘
- **원인:** `approxPolyDP`가 반환한 4개 꼭짓점의 순서가 `dst`의 `[TL, TR, BR, BL]` 순서와 맞지 않거나, 45° 마름모에서 `x+y` 합·차 정렬에 동점이 생겨 같은 점이 두 번 들어갔습니다.
- **해결:** 반드시 `src/geometry.py`의 `order_points()`(합·차 + 동점 시 `atan2` 각도 폴백)를 거친 뒤 `getPerspectiveTransform`에 넘깁니다.

### 7. `cv2.resize` 후 가로·세로가 뒤바뀜
- **원인:** NumPy `img.shape`는 `(height, width)` 순서인데, `cv2.resize(img, dsize)`는 `(width, height)` 순서입니다.
- **해결:** `h, w = img.shape[:2]`로 꺼낸 뒤 `cv2.resize(img, (round(w * scale), round(h * scale)))`처럼 `(w, h)` 순서로 넘깁니다.

### 8. macOS에서 `q`를 눌러도 OpenCV 창이 안 닫히고 멈춤
- **원인:** macOS Cocoa 이벤트 루프는 `cv2.destroyAllWindows()`만 호출하면 창 닫기 이벤트가 바로 처리되지 않아 창이 남아 있을 수 있습니다.
- **해결:** `finally:` 블록에서 `cv2.destroyAllWindows()` 뒤에 `for _ in range(5): cv2.waitKey(1)`을 호출해 이벤트를 비워 줍니다 (`src/gui.py`, `src/webcam.py` 참고).

### 9. macOS에서 웹캠 모드(`--mode webcam`) 실행 시 카메라가 열리지 않음
- **원인:** 터미널 앱(Terminal / iTerm2 / VS Code / Antigravity)에 카메라 접근 권한이 허용되지 않았거나, 내장 카메라 번호가 `0`이 아닐 수 있습니다.
- **해결:** `시스템 설정 → 개인정보 보호 및 보안 → 카메라`에서 사용 중인 터미널 앱을 허용하고, 필요하면 `--camera 1`로 다른 장치를 지정합니다.

### 10. 노트북에서 `ModuleNotFoundError: No module named 'src'`
- **원인:** 노트북이 `studys/` 폴더 안에서 실행되면 파이썬의 모듈 탐색 경로(`sys.path`)에 상위 프로젝트 폴더가 자동으로 들어가지 않습니다.
- **해결:** 노트북 첫 셀에 아래 3줄을 넣어 프로젝트 루트를 `sys.path`에 추가합니다.
  ```python
  import sys
  from pathlib import Path
  ROOT = Path.cwd().parent if Path.cwd().name == "studys" else Path.cwd()
  if str(ROOT) not in sys.path:
      sys.path.insert(0, str(ROOT))
  ```
