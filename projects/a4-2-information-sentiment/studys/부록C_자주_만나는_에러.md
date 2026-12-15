# 부록 C. 자주 만나는 에러

이 과제를 하며 실제로 만나기 쉬운 에러와 경고를 증상 → 원인 → 해결 순서로 모았습니다. 에러 메시지는 이 저장소 환경(Python 3.13, macOS)에서 직접 확인한 문구이고, 버전에 따라 조금 다를 수 있습니다.

## 1. 환경과 라이브러리

### 1-1. KoNLPy: JVM을 찾지 못함
**증상**
```
jpype._jvmfinder.JVMNotFoundException: No JVM shared library file (libjvm.dylib) found.
Try setting up the JAVA_HOME environment variable properly.
```
(Windows는 `jvm.dll`, Linux는 `libjvm.so`)

**원인**: Okt는 자바로 만든 분석기라 JDK가 필요한데, 설치되지 않았거나 파이썬이 위치를 모릅니다(1장 1.4절).

**해결**
1. JDK 8 이상 설치. macOS 예: `brew install openjdk@11`
2. 설치 안내대로 `JAVA_HOME`을 설정하고 터미널(또는 Jupyter 커널)을 **다시 시작**
3. 확인: `java -version`, 파이썬에서 `os.environ.get("JAVA_HOME")`

> Jupyter에서 `JAVA_HOME`을 바꾼 뒤에도 에러가 나면, 커널이 예전 환경 변수를 들고 있는 것입니다. 커널을 재시작하세요.

### 1-2. KoNLPy: 첫 호출이 느림
**증상**: `Okt()`나 첫 `okt.pos()`가 수 초 걸립니다.

**원인**: JVM을 띄우고 사전을 읽는 초기화 비용입니다. 에러가 아닙니다.

**해결**: 분석기를 **한 번만** 만들어 재사용합니다. 프로젝트 파이프라인은 언어별 분석기를 딕셔너리에 저장하고, 테스트는 `@pytest.fixture(scope="module")`로 파일당 한 번만 만듭니다(19, 30장).

### 1-3. NLTK: 리소스를 찾지 못함
**증상**
```
LookupError:
**********************************************************************
  Resource 'vader_lexicon' not found.
  Please use the NLTK Downloader to obtain the resource:

  >>> import nltk
  >>> nltk.download('vader_lexicon')
```

**원인**: NLTK 패키지와 데이터(사전, 코퍼스)는 따로 설치됩니다.

**해결**: 메시지대로 `nltk.download("vader_lexicon")`, `nltk.download("movie_reviews")`. 프로젝트는 `src/data.py`의 `ensure_nltk_resources()`가 없을 때만 자동으로 내려받습니다(1장 1.5절). 회사·학교망에서 내려받기가 막히면 다른 네트워크에서 받은 `nltk_data` 폴더를 복사하고 `NLTK_DATA` 환경 변수로 위치를 알려 줍니다.

### 1-4. `ModuleNotFoundError: No module named 'src'`
**원인**: 노트북이나 스크립트가 프로젝트 폴더가 아닌 곳에서 실행되어 `src` 패키지를 찾지 못합니다.

**해결**: 노트북 첫머리의 경로 설정 셀(`sys.path.insert(0, str(PROJECT_DIR))`)을 먼저 실행합니다. 스크립트는 `main.py`처럼 자기 위치 기준으로 경로를 넣습니다(1장 1.3절).

### 1-5. `ModuleNotFoundError: No module named 'sklearn'` (설치했는데도)
**원인**: 패키지를 설치한 파이썬과 실행하는 파이썬이 다릅니다. 시스템 `python3`로 실행하면 uv 가상환경의 패키지를 못 봅니다.

**해결**: `uv run python ...`, `uv run jupyter ...`처럼 항상 uv 환경으로 실행합니다. 패키지는 `uv add`로 추가합니다(1장 1.1절).

## 2. 정규표현식

Python 3.13부터 정규식 컴파일 에러의 클래스 이름이 `re.PatternError`로 바뀌었습니다(`re.error`는 같은 클래스의 별칭이라 `except re.error`도 그대로 동작). 3.12 이하에서는 `re.error`로 표시됩니다.

### 2-1. 후방 탐색 길이
**증상**
```
re.PatternError: look-behind requires fixed-width pattern
```
**원인**: `(?<=\d+)원`, `(?<=a|bc)x`처럼 후방 탐색 안에 길이가 변하는 패턴을 썼습니다. 파이썬 `re`는 고정 길이만 허용합니다.

**해결**
- 대안마다 후방 탐색을 따로 둡니다: `(?<=a|bc)` → `(?:(?<=a)|(?<=bc))`. 또는 대안끼리 길이를 맞춥니다(`(?<=ab|cd)`는 허용)
- 후방 탐색 대신 앞부분까지 캡처하고 필요한 그룹만 씁니다: `(\d+)(원)`
- "앞에 숫자가 **없어야** 한다"는 한 글자만 보면 충분한 경우가 많습니다: `(?<!\d)` (9장)

### 2-2. 괄호·범위·수량자 실수
| 메시지 | 원인 예 | 해결 |
|---|---|---|
| `missing ), unterminated subpattern at position 0` | `(abc` | 괄호 짝 맞추기. `re.VERBOSE`로 줄을 나누면 찾기 쉬움 |
| `bad character range z-a at position 1` | `[z-a]` | 범위는 작은 쪽부터. 하이픈 자체는 `[-a-z]`처럼 맨 앞이나 `\-` |
| `min repeat greater than max repeat at position 2` | `a{2,1}` | `{최소,최대}` 순서 |
| `redefinition of group name 'y' as group 2; was group 1` | `(?P<y>\d)(?P<y>\d)` | 대안마다 다른 이름을 쓰거나(`yy`, `y4`) 결과를 코드에서 합침 |

### 2-3. 에러는 없는데 결과가 이상함
| 증상 | 원인 | 해결 |
|---|---|---|
| `findall`이 전체 매칭이 아니라 일부(튜플)만 돌려줌 | 패턴에 캡처 그룹이 있으면 `findall`은 그룹만 돌려줌. `(\d{3})-(\d{4})` → `[('010', '1234')]` | 묶기만 할 곳은 `(?:...)`, 전체가 필요하면 `finditer` + `m.group(0)` (8장) |
| `\b`가 한글 뒤에서 동작하지 않음 | `\w`가 한글도 포함해 `5678로` 사이에 경계가 없음 | `(?<!\d)`, `(?!\d)` 숫자 경계를 직접 만듦 (9장) |
| 전각 숫자 `１２３`이 `\d`에 맞음 | 파이썬 `\d`는 유니코드 숫자 | `[0-9]` 또는 `re.ASCII` (6장) |
| `"\b"`가 아무것도 못 찾음 | raw string이 아니라 백스페이스 문자가 됨 | `r"\b"` (5장) |
| 아주 긴 입력에서 멈춘 듯 느림 | 중첩 수량자 `(a+)+`의 백트래킹 폭발 | 수량자 중첩을 없애고 구체적인 문자 클래스 사용 (7장) |
| `re.VERBOSE` 패턴에서 공백·`#`이 무시됨 | VERBOSE는 패턴 안 공백과 `#` 뒤를 주석으로 봄 | 글자 공백은 `\ ` 또는 `[ ]`, `#`은 `\#` (10장) |
| 대안에서 짧은 쪽만 잡힘 | `Jan\|January`처럼 같은 위치에서 왼쪽 대안이 먼저 맞음 | 긴(구체적인) 대안을 앞에 (8장) |

## 3. 형태소 분석과 감성 분석

| 증상 | 원인 | 해결 |
|---|---|---|
| `좋았어요`가 사전에서 안 찾아짐 | 공백 자르기라 활용형이 그대로 | Okt `pos(norm=True, stem=True)`로 원형 복원 (19장) |
| `맛있는데`의 절 경계가 사라짐 | `stem=True`가 연결어미를 지움 | 표면형(`stem=False`)을 함께 받아 경계 토큰 삽입 (19장) |
| `재미있지 못했다`가 0점 | `못`+`하다`가 KNU 감성어 `못하다`(-2)로 잡혀 상쇄 | 용언 뒤 `못`을 후행 부정어 `못하다`로 결합 (19, 24장) |
| `didn’t`의 부정이 사라짐 | 둥근 아포스트로피 `’`가 토크나이저 패턴에 없음 | 토큰화 전에 `’` → `'` 정규화 (19장) |
| `빨라요`가 사전에 없음 | Okt가 원형을 `빨르다`로 잘못 복원 | 분석기 한계. 사용자 사전이나 원형 보정 목록 (33장) |
| 강조어 단어(`완전`)의 점수가 사라짐 | 강조어 규칙을 켜면 강조어는 감성어로 세지 않음 | 의도된 동작. 뒤에 감성어가 없으면 점수가 0이 됨 (22장) |
| 영어 리뷰가 대부분 긍정으로 판정됨 | Pollyanna 효과로 장문 점수가 양수로 쏠림 | 100토큰당 기준점(3.5) 사용 (25장) |
| 같은 문장을 여러 설정으로 분석하니 너무 느림 | 설정마다 형태소 분석을 반복 | 토큰화는 한 번, `analyze_tokens`로 재사용 (19, 27장) |

## 4. Pandas, JSON, 그래프

### 4-1. JSON에 한글이 `연`처럼 저장됨
**원인**: `json.dumps`의 기본값 `ensure_ascii=True`가 ASCII 밖 문자를 이스케이프합니다. 파일을 읽으면 원래 글자로 돌아오지만 사람이 읽기 어렵습니다.

**해결**: `json.dumps(obj, ensure_ascii=False, indent=2)`, 파일은 `encoding="utf-8"`로 쓰고 읽기 (2장 2.8절).

### 4-2. 그래프에 한글이 □로 나옴
**증상**
```
UserWarning: Glyph 44032 (\N{HANGUL SYLLABLE GA}) missing from font(s) DejaVu Sans.
```
**원인**: matplotlib 기본 글꼴(DejaVu Sans)에 한글이 없습니다.

**해결**: 한글 글꼴 지정 + 마이너스 기호 깨짐 방지 (3장 3.7절)
```python
import platform
plt.rcParams["font.family"] = {"Darwin": "AppleGothic", "Windows": "Malgun Gothic"}.get(platform.system(), "NanumGothic")
plt.rcParams["axes.unicode_minus"] = False
```
`findfont: Failed to find font weight bold for AppleGothic` 경고는 굵은 글꼴이 없어 보통 굵기로 대신 그린다는 뜻이라 무시해도 됩니다.

### 4-3. 노트북에서 그림이 안 나옴
**증상**
```
UserWarning: FigureCanvasAgg is non-interactive, and thus cannot be shown
```
**원인**: `src.evaluate`를 불러오면 파일 저장용 백엔드(Agg)로 바뀌어 `plt.show()`가 화면에 그리지 못합니다.

**해결**: 그림 셀 첫 줄에 `%matplotlib inline`. 이때 매직 명령 **같은 줄에 주석을 달면** `UsageError: unrecognized arguments`가 납니다. 주석은 윗줄에 씁니다(27장).

### 4-4. NSMC 리뷰 중 `nan`이 섞임
**원인**: 원본에 빈 리뷰가 있어 Pandas가 결측값(`NaN`, 실수형)으로 읽습니다. 그대로 `astype(str)`을 하면 `"nan"`이라는 글자가 리뷰가 되고, 문자열 메서드를 바로 쓰면 오류가 납니다.

**해결**: `pd.read_csv(path, sep="\t")` 뒤 **먼저** `dropna(subset=["document", "label"])`, 그다음 `astype(str).str.strip()`과 길이 필터 (3장, `src/data.py`의 로더).

### 4-5. 표의 개수 열이 `231.0`처럼 소수로 나옴
**원인**: 정수와 실수가 섞인 딕셔너리로 DataFrame을 만들면 열이 실수형이 되거나, 행렬을 뒤집을 때(`.T`) 자료형이 합쳐집니다.

**해결**: 개수 열만 `table[col].astype(int)`로 바꿉니다. 전체에 `astype(int)`를 하면 정확도 열이 0으로 잘리니 주의합니다.

## 5. 평가와 데이터

| 증상 | 원인 | 해결 |
|---|---|---|
| 개발 점수는 높은데 평가 점수가 낮음 | 개발 데이터에 맞춰진 규칙(과적합) | 정상입니다. 평가 점수를 보고 규칙을 고치지 말고 한계로 기록 (17, 27장) |
| 다시 돌릴 때마다 결과가 조금씩 다름 | 샘플링·부트스트랩 시드 미고정 | `random_state`, `np.random.default_rng(seed)` 고정 (3, 27장) |
| 평가와 개발 데이터가 겹친 것 같음 | 같은 파일에서 따로 뽑음 | id 교집합이 0인지 확인. 개발 로더는 평가 id를 빼고 뽑음 (27장) |
| `main.py --eval` 후 README 숫자와 다름 | 규칙을 고친 뒤 README를 갱신하지 않음 | 평가 → `outputs/` → README 순서로 함께 갱신 (30장) |
| 노트북 실습 중 `outputs/` 파일이 바뀜 | 노트북에서 프로젝트 평가를 그대로 실행 | `tempfile.TemporaryDirectory()`에 쓰고, 모듈 설정은 `try/finally`로 되돌림 (30장) |
