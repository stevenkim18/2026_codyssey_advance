# 부록 B. 용어집

이 자료에 나온 용어를 한국어와 영어로 함께 적었습니다. 설명은 이 과제에서 쓰는 뜻 위주입니다. 오른쪽 열은 처음 자세히 다룬 장입니다.

## 정규표현식과 정보 추출

| 용어 | 영어 | 뜻 | 장 |
|---|---|---|---|
| 정규표현식 | regular expression (regex) | 문자열의 모양을 기술하는 작은 언어. 파이썬 `re` 모듈 | 5 |
| raw string | raw string literal | `r"..."`. 역슬래시를 글자 그대로 두는 문자열 | 5 |
| 메타문자 | metacharacter | 특별한 뜻을 가진 문자: `. ^ $ * + ? { } [ ] \ \| ( )` | 6 |
| 이스케이프 | escape | 메타문자를 글자 그대로 쓰려고 `\`를 붙이는 것(`\.`, `\$`). `re.escape` | 5 |
| 문자 클래스 | character class | `[...]` 안의 문자 중 하나. `[^...]`는 부정 | 6 |
| 축약 클래스 | shorthand class | `\d`, `\w`, `\s`와 대문자 반대형. 파이썬에서는 유니코드 기준 | 6 |
| 수량자 | quantifier | 앞 요소의 반복 횟수: `*`, `+`, `?`, `{m,n}` | 7 |
| 탐욕적 / 게으른 매칭 | greedy / lazy (non-greedy) | 가능한 한 길게 / 짧게 맞추기. `*?`, `+?`가 게으른 수량자 | 7 |
| 백트래킹 | backtracking | 실패하면 앞 선택을 되돌려 다시 시도하는 엔진 동작. 중첩 수량자에서 폭발할 수 있음(catastrophic backtracking) | 7 |
| 그룹 / 캡처 | group / capture | `( )`로 묶고, 맞은 부분을 꺼낼 수 있게 저장 | 8 |
| 이름 그룹 | named group | `(?P<name>...)`, `m["name"]`, `groupdict()` | 8 |
| 비캡처 그룹 | non-capturing group | `(?:...)`. 묶기만 하고 저장하지 않음 | 8 |
| 대안 | alternation | `A\|B`. 왼쪽부터 시도 | 8 |
| 역참조 | backreference | `(?P=name)`, `\1`. 앞에서 캡처한 것과 같은 문자열 | 8 |
| 단어 경계 | word boundary | `\b`. `\w`와 `\W` 사이. 한글 뒤 조사에서는 생기지 않음 | 9 |
| 전방 탐색 | lookahead | `(?=...)`, 부정형 `(?!...)`. 뒤를 확인만 하고 소비하지 않음 | 9 |
| 후방 탐색 | lookbehind | `(?<=...)`, 부정형 `(?<!...)`. 파이썬은 고정 길이만 허용 | 9 |
| 숫자 경계 | digit boundary | `(?<!\d)...(?!\d)`. 긴 숫자열 속 일부를 잡지 않게 직접 만든 경계 | 9 |
| 플래그 | flag | `re.IGNORECASE`, `re.VERBOSE`, `re.MULTILINE`, `re.ASCII` | 10 |
| 정보 추출 | information extraction (IE) | 글에서 정해진 종류의 정보(이메일, 날짜 등)를 뽑는 일 | 4, 11 |
| 엔티티 | entity | 추출 대상 하나. 이 프로젝트의 `ExtractedEntity`(종류, 원문, 정규화 값, 위치) | 11 |
| 정규화 | normalization | 표기가 다른 같은 값을 하나의 표준 형식으로(`2024.07.01` → `2024-07-01`) | 11 |
| ISO 8601 | ISO 8601 | 날짜의 국제 표준 형식 `YYYY-MM-DD` | 15 |
| 스팬 | span | 원문에서 매칭된 위치 `(시작, 끝)`. 끝은 포함하지 않음 | 5, 11 |
| 오탐 / 미탐 | false positive / false negative | 아닌 것을 잡음(FP) / 있는 것을 놓침(FN) | 17 |
| 다중 집합 매칭 | multiset matching | 같은 값이 여러 번 나와도 정답 개수만큼만 TP로 세는 비교 | 17 |
| 개발셋 / 검증셋 | development set / held-out set | 규칙을 고치는 데 쓴 데이터 / 고치는 데 쓰지 않고 성능을 재는 데이터 | 17, 27 |
| 회귀 테스트 | regression test | 고친 버그가 다시 생기지 않는지 확인하는 테스트 | 16, 30 |

## 감성 분석

| 용어 | 영어 | 뜻 | 장 |
|---|---|---|---|
| 감성 분석 | sentiment analysis | 글쓴이의 태도(긍정·부정)를 판단하는 일 | 4, 18 |
| 극성 | polarity | 긍정 / 부정 (/ 중립). 점수의 부호 | 18 |
| 강도 | intensity | 감성의 세기. 점수의 크기 | 18 |
| 감성 사전 | sentiment lexicon | 단어 → 점수 딕셔너리. KNU(-2~+2), VADER(-4~+4) | 18 |
| 표제어 | headword, entry | 사전에 실린 단어 형태 | 18 |
| OOV | out-of-vocabulary | 사전(또는 어휘)에 없는 단어 | 18 |
| 도메인 / 도메인 사전 | domain / domain lexicon | 글의 분야 / 그 분야에 맞게 추가·재정의한 단어 목록 | 23 |
| 코퍼스 | corpus | 분석 대상 글 모음. NSMC, movie_reviews | 4 |
| 토큰 / 토큰화 | token / tokenization | 처리 단위 / 글을 그 단위로 자르기 | 19 |
| 형태소 | morpheme | 뜻을 가진 가장 작은 말의 단위 | 19 |
| 교착어 | agglutinative language | 어간에 어미·조사가 붙어 단어가 만들어지는 언어(한국어) | 19 |
| 어간 추출 / 원형 복원 | stemming / lemmatization | 활용형을 기본형으로(`좋았어요` → `좋다`). Okt `stem=True` | 19 |
| 품사 태깅 | part-of-speech (POS) tagging | 토큰마다 품사 붙이기. Okt `pos()` | 19 |
| 연결어미 | connective ending | 절을 잇는 어미(`-는데`, `-지만`). 이 프로젝트에서 절 경계 | 19 |
| 바이그램 | bigram | 연속한 두 토큰. 쪼개진 복합어(`인생`+`영화`)를 찾는 데 씀 | 19 |
| 절 경계 | clause boundary | 부정어·강조어의 영향이 넘지 않는 지점(`,`, `는데`, `but`) | 19, 21 |
| 부정어 | negator | 극성을 뒤집는 말. 선행(`안`, `not`) / 후행(`않다`, `없다`) | 21 |
| 영향 범위 | scope, window | 부정어·강조어가 미치는 토큰 거리 | 21 |
| 강조어 / 약화어 | intensifier / diminisher (booster / dampener) | 강도를 키우는 / 줄이는 말(`정말` ×1.5, `조금` ×0.6) | 22 |
| 이중부정 | double negation | 부정의 부정. `나쁘지 않다`(×-0.7), `안 좋지 않다`(×0.75) | 22 |
| 부정극어 | negative polarity item (NPI) | 부정문에서 주로 쓰이는 말(`별로`, `전혀`, `그다지`) | 22, 24 |
| 부정 일치 | negative concord | 부정극어와 부정 서술어가 함께 부정 하나를 이루는 현상 | 24 |
| 단독 부정어 | standalone negator | 수식할 감성어 없이 혼자 부정을 뜻하는 말(`별로임`, `볼 게 없다`) | 24 |
| 대조 후행절 | post-contrast clause | `-지만` 뒤의 절. 결론인 경우가 많아 ×1.5 | 24 |
| 동음이의어 | homonym | 글자는 같고 뜻이 다른 말(`해` 해로움 / 하다의 활용) | 24 |
| Pollyanna 효과 | Pollyanna hypothesis | 사람들이 긍정어를 부정어보다 더 자주 쓰는 경향 | 25 |
| 밀도 | density | 문서 길이로 나눈 점수(100토큰당 점수) | 25 |
| 반어 / 비꼼 | irony / sarcasm | 말과 반대 뜻으로 말하기. 단어 점수로 다루기 어려움 | 28 |
| 속성 기반 감성 분석 | aspect-based sentiment analysis (ABSA) | 대상의 측면(음식, 가격)마다 극성을 판단 | 33 |
| 암시 속성어 | implicit aspect cue | 속성어 없이 속성을 드러내는 단어(`비싸다` → 가격) | 33 |
| trace | trace | 판정의 계산 과정 기록 | 20 |

## 평가와 통계

| 용어 | 영어 | 뜻 | 장 |
|---|---|---|---|
| 정답 데이터 | gold standard, ground truth | 사람이 정한 정답 | 4, 17 |
| 혼동 행렬 | confusion matrix | 정답 × 예측 조합별 개수 표 | 26 |
| 정확도 | accuracy | 전체 중 맞힌 비율 | 26 |
| 정밀도 | precision | 양성이라고 한 것 중 맞은 비율. TP / (TP + FP) | 17, 26 |
| 재현율 | recall | 실제 양성 중 찾은 비율. TP / (TP + FN) | 17, 26 |
| F1 | F1 score | 정밀도와 재현율의 조화 평균 | 17 |
| 마이크로 / 매크로 평균 | micro / macro average | 개수를 합쳐 계산 / 클래스(패턴)별로 계산해 평균 | 17, 26 |
| Binary F1 / Macro F1 | binary F1 / macro F1 | 양성 클래스 하나의 F1 / 클래스별 F1의 평균 | 26 |
| 중립 매핑 | neutral mapping | 이진 평가에서 중립 예측을 한쪽(이 프로젝트는 부정)으로 보내기 | 20, 26 |
| 판정 비율 | coverage | 중립이 아닌(판정한) 예측의 비율 | 26 |
| 엄격 정확도 | strict accuracy | 중립을 모두 오답으로 센 정확도 | 26 |
| 기준선 | baseline | 비교의 출발점(규칙 없이 사전만) | 20 |
| Ablation | ablation study | 구성 요소를 하나씩 더하거나 빼며 기여를 재는 실험 | 27 |
| 과적합 | overfitting | 특정 데이터의 우연한 성질까지 맞춰 새 데이터에서 성능이 떨어지는 것 | 27 |
| 데이터 누설 | data leakage | 평가 데이터의 정보가 개발·학습에 새어 들어가는 것 | 27, 32 |
| 시드 | random seed | 난수 생성의 시작값. 고정하면 같은 샘플이 다시 나옴(재현성) | 3, 27 |
| 균형 샘플링 | balanced sampling | 클래스별로 같은 수를 뽑기 | 3, 32 |
| 부트스트랩 | bootstrap | 데이터에서 복원 추출을 반복해 통계량의 분포를 추정 | 27 |
| 짝지은 부트스트랩 | paired bootstrap | 두 시스템을 같은 표본 묶음으로 비교하는 부트스트랩 | 27 |
| 신뢰구간 | confidence interval (CI) | 추정값의 불확실성 범위. 95% CI가 0을 포함하면 차이를 확신할 수 없음 | 27 |
| 격자 탐색 | grid search | 후보 값 조합을 모두 시도해 비교 | 22, 25 |
| 로그 오즈(비) | log odds (ratio) | 두 그룹의 오즈 비에 로그를 씌운 값. 단어의 치우침 정도 | 23 |
| 평활화 | smoothing | 0번 나온 경우 계산이 깨지지 않게 작은 값(0.5)을 더하기 | 23 |
| 문서 빈도 | document frequency (DF) | 단어가 나온 문서 수 | 23, 29 |

## 머신러닝과 통계 기반 방법

| 용어 | 영어 | 뜻 | 장 |
|---|---|---|---|
| 규칙 기반 / 통계 기반 | rule-based / statistical | 사람이 규칙을 정함 / 데이터에서 배움 | 4, 29 |
| 학습 데이터 / 평가 데이터 | training data / test (evaluation) data | 모델이 배우는 데이터 / 성능을 재는 데이터 | 32 |
| 특성 | feature | 예시를 나타내는 숫자 하나 | 32 |
| TF-IDF | term frequency-inverse document frequency | 문서 안 빈도 × 드문 정도. 문서를 벡터로 | 29, 32 |
| 글자 n-gram | character n-gram | 연속한 n개 글자 조각. `char_wb`는 단어 경계 안에서만 | 32 |
| 희소 행렬 | sparse matrix | 대부분 0인 행렬을 0이 아닌 값만 저장하는 형식(`csr_matrix`) | 32 |
| 로지스틱 회귀 | logistic regression | 가중합을 시그모이드로 확률로 바꾸는 분류 모델 | 32 |
| 시그모이드 | sigmoid | $1/(1+e^{-z})$. 실수를 0~1로 | 32 |
| 규제 | regularization | 가중치가 너무 커지지 않게 하는 장치. sklearn의 `C`(작을수록 강함) | 32 |
| 학습 곡선 | learning curve | 학습 데이터 크기에 따른 성능 그래프 | 32 |
| 하이브리드 | hybrid | 규칙 점수를 통계 모델의 특성으로 넣는 등 두 방식을 결합 | 29, 32 |
| 교차 검증 | cross-validation | 학습 데이터를 나눠 돌려 가며 값을 고르는 방법 | 32 |

## 개인정보와 개발 도구

| 용어 | 영어 | 뜻 | 장 |
|---|---|---|---|
| 개인정보 마스킹 | PII masking | 개인 식별 정보를 `*`로 가리기 | 31 |
| Luhn 체크섬 | Luhn checksum (mod 10) | 카드번호 마지막 자리 검증 알고리즘 | 31 |
| 가상환경 | virtual environment | 프로젝트별로 분리한 파이썬 패키지 공간. 이 저장소는 `uv` | 1 |
| JVM | Java Virtual Machine | Okt가 동작하는 자바 실행 환경. KoNLPy가 JPype로 띄움 | 1 |
| CLI | command-line interface | 터미널 명령으로 쓰는 프로그램. `argparse` | 30 |
| 파이프라인 | pipeline | 여러 처리 단계를 차례로 잇는 구조 | 30 |
| 단위 테스트 | unit test | 함수 하나의 동작을 확인하는 테스트. `pytest` | 2, 30 |
| 픽스처 | fixture | 테스트에 필요한 객체를 준비하는 pytest 기능 | 30 |
| 재현성 | reproducibility | 같은 코드·데이터·시드로 같은 결과가 나오는 성질 | 27, 30 |
