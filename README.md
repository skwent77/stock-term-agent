# stock-term-agent

한국어 주식 용어를 의미 기반으로 검색하고, 검색된 문서를 근거로 AI가 설명하는
투자교육용 RAG 서비스입니다. 답변 화면에 사용한 용어, 관련도, 출처와 데이터
버전을 함께 표시합니다.

용어 데이터는 직접 구축한 `stock_terms.json` 하나뿐이고, 여기에 근거가 없는
질문에는 답하지 않습니다.

데모: https://web-production-f8fbb2.up.railway.app/

<img width="1055" height="317" alt="image" src="https://github.com/user-attachments/assets/14fc34f5-016d-402f-82df-2f7934c9e9d4" />

## 검색 구조

질문 하나는 두 단계를 거칩니다.

1. **후보 추출** — 질문을 `intfloat/multilingual-e5-small`로 임베딩해서 Chroma에서
   가장 가까운 용어 10개를 가져옵니다(코사인 거리).
2. **재정렬과 근거 판정** — `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`이 질문과
   후보를 한 쌍씩 읽고 0~1 관련도를 매깁니다. 0.15 미만은 버리고 상위 3개만 답변
   근거로 씁니다. 남는 용어가 없으면 LLM을 호출하지 않고 근거가 없다고 답합니다.

화면에 %로 보이는 값은 2단계의 관련도이고 코사인 유사도가 아닙니다. 두 모델 모두
로컬에서 돌기 때문에 검색 단계에는 외부 API 키가 필요 없습니다.

## 임베딩 모델 선택 기준

- 한국어 질문으로 한국어 용어 문서를 찾을 수 있을 것. 질문은 짧고("배당이 뭐야")
  문서는 용어·영문·정의·예시가 붙은 긴 글이라 길이와 형태가 다릅니다.
- 외부 API 없이 CPU에서 돌 것. 배포 컨테이너 안에서 실행하고 호출 비용을 없애기
  위해서입니다.
- 이미 쓰고 있는 `sentence-transformers`로 불러올 수 있을 것. 의존성을 늘리지
  않습니다.

처음에는 `paraphrase-multilingual-MiniLM-L12-v2`를 썼는데, 뜻이 비슷한 문장끼리
묶도록 학습된 모델이라 질문으로 문서를 찾는 데는 맞지 않았습니다. "배당이 뭐야"를
물으면 `배당`이 47개 중 43위였습니다. 질문-문서 검색용으로 학습된
`multilingual-e5-small`과 같은 문항으로 비교했습니다(임베딩 검색만, 리랭커 없이).

| 모델 | 직접 만든 14문항 1위 | 3위 안 | 용어명 47문항 1위 |
|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 | 3/14 | 5/14 | 3/47 |
| multilingual-e5-small | 12/14 | 14/14 | 47/47 |

두 모델 모두 384차원이고 크기도 비슷해서(약 470MB) 배포 부담은 그대로입니다.
e5 계열은 `query: `/`passage: ` 접두어를 권장하지만 이 데이터에서는 붙여도 결과가
같아서 붙이지 않았습니다.

리랭커와 근거 기준까지 적용한 최종 결과는 다음과 같습니다.

| 질문 | 결과 |
|---|---|
| 직접 만든 14문항 | 정답이 근거에 포함 13, 근거 없음으로 거절 1 |
| 용어명 47문항("PER 뜻 알려줘" 형태) | 정답 포함 45, 거절 2 |
| 용어집 밖 16문항(날씨, 종목 추천 등) | 거절 13, 통과 3 |

알고 있는 한계입니다.

- 비교한 임베딩 모델은 위 두 개뿐입니다. 더 큰 모델은 재보지 않았습니다.
- 평가 문항이 61개로 적고, 기준값 0.15도 같은 문항으로 정했습니다. 평가
  스크립트는 아직 저장소에 없습니다.
- 리랭커는 순위를 더 올려주지는 못했습니다(임베딩만으로 3위 안 14/14). 용어집 밖
  질문을 걸러내는 역할을 하는 대신, "시가 뜻 알려줘"처럼 용어집에 있는데도
  거절되는 질문이 3개 생겼습니다.

임베딩 모델을 바꾸면 기존 컬렉션을 반드시 다시 만들어야 합니다. 두 모델의 차원이
같아서 그대로 두면 오류 없이 엉뚱한 결과가 나옵니다. `python stock_terms.py`를
실행한 뒤 `rebuild`를 입력합니다.

## 로컬 웹 실행

Chroma와 웹 애플리케이션을 함께 실행합니다.

```bash
cp .env.example .env
# .env에 ANTHROPIC_API_KEY 입력
docker compose up --build
```

브라우저에서 `http://localhost:8080`에 접속합니다. 첫 질문에서는 임베딩·리랭커
모델 다운로드와 47개 용어 인덱싱 때문에 시간이 더 걸릴 수 있습니다.

## Railway 배포

Railway에서는 Compose 파일을 직접 실행하지 않고 두 서비스를 따로 만듭니다.

1. 이 저장소를 GitHub에 올리고 Railway에서 빈 프로젝트를 만듭니다.
2. Docker Image 서비스 `chroma`를 만들고 이미지에 `chromadb/chroma:1.5.9`를 지정합니다.
3. `chroma` 서비스에 Railway Volume을 `/data` 경로로 연결합니다.
4. 같은 프로젝트에 GitHub 저장소 기반 서비스 `web`을 추가합니다. 루트의
   `Dockerfile`과 `railway.toml`이 자동으로 사용됩니다.
5. `web` 서비스 Variables에 아래 값을 설정합니다.

```text
ANTHROPIC_API_KEY=발급받은_키
CHROMA_HOST=chroma.railway.internal
CHROMA_PORT=8000
CHROMA_SSL=false
CHROMA_COLLECTION=stock-terms
```

6. `web` 서비스의 Networking에서 공개 도메인을 생성합니다. Chroma에는 공개
   도메인을 만들지 않습니다.
7. `https://생성된주소/health`가 `{"status":"ok"}`를 반환하는지 확인한 뒤 웹에서
   질문을 전송합니다.

Railway의 서비스 이름을 `chroma`가 아닌 다른 이름으로 만들었다면
`CHROMA_HOST`도 `<서비스이름>.railway.internal`로 바꿔야 합니다. 이 서비스의
답변은 투자 권유가 아니라 교육 목적입니다.
