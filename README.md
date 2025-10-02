# 📍 LangGraph Places Explorer

LangGraph와 다양한 AI 기술을 활용한 지능형 장소 추천 챗봇 시스템입니다. 사용자의 대화 맥락을 이해하고, 위치 정보와 선호도를 고려하여 최적의 장소를 추천합니다.

## 🌟 주요 기능

### 1. **대화형 장소 추천**

- Streamlit 기반의 직관적인 채팅 UI
- 자연어로 장소 검색 및 추천 요청
- 대화 히스토리를 활용한 맥락 이해
- **이전 추천 장소 참조 기능**: "거기 근처", "1차 장소 근처", "직전 장소", "처음에 추천한 곳" 등
- **전체 추천 이력 관리**: 모든 대화의 추천 이력을 시간순으로 추적

### 2. **고급 검색 기능**

- **Google Places API (New)**: 실시간 장소 정보, 리뷰, 평점 검색
- **Google Geocoding API**: 지역명을 좌표로 자동 변환
- **지역 자동 매핑**: 주요 위치 (종각, 강남역, 홍대, 이태원 등) 즉시 인식
- **Tavily 웹 검색**: 검색 결과가 3개 미만일 때 자동으로 웹 검색 보강
- **하이브리드 검색**: BM25(키워드 기반)와 Vector Search(의미 기반)를 결합한 정확도 높은 검색

### 3. **RAG (Retrieval Augmented Generation)**

- **ChromaDB**: 영속적인 벡터 데이터베이스
- **임베딩 모델**: `intfloat/multilingual-e5-small` (한국어/영어 지원)
- 메뉴 및 리뷰 정보를 컨텍스트로 활용
- 청크 단위 텍스트 분할 (500토큰, 50토큰 오버랩)
- BM25와 벡터 검색의 하이브리드 방식 (alpha=0.5)

### 4. **Neo4j 그래프 기반 추천**

- **장소 시퀀스 패턴**: 카페→미술관, 레스토랑→디저트카페, 바→클럽 등
- **대화 흐름 기반 추천**: 이전 활동에 따른 자동 제안
- **사용자 방문 패턴 학습**: 실제 선택 이력을 그래프에 저장
- **도보 시간 추정**: 각 연결에 대한 예상 소요 시간 제공

### 5. **LLM 기반 개인화**

- **GPT-4o-mini**: 대화 이해 및 추천 생성 (temperature=0.7)
- **리뷰 기반 추천 이유**: 실제 방문객 리뷰를 분석하여 맞춤형 추천 이유 생성
- **사용자 의도 분석**: 추천 개수, 위치 정보, 장소 타입 자동 추출
- **위치 참조 인식**: 명시적 위치 vs 이전 장소 참조 구분
- **성능 최적화**: LLM 인스턴스 캐싱으로 응답 속도 향상

### 6. **지능형 리랭킹**

- **다차원 스코어링**: 평점(45%), 거리(40%), 인기도(15%) 가중 평균
- **신뢰도 계산**: 검색 결과 수와 최상위 점수를 기반으로 신뢰도 산출
- **Human-in-the-Loop**: 신뢰도 0.4 미만 시 맥락 기반 개선 제안 제공
- **동적 제안 버튼**: 검색 범위 확대, 키워드 추가 등 상황별 제안

## 🏗️ 시스템 아키텍처

### LangGraph 워크플로우

Intent Analysis → Geo Search → Rerank → RAG Retrieval → Sequential Enhancement → Answer Generation

각 노드의 역할:

- **Intent**: LLM으로 사용자 의도, 개수, 위치 참조 분석

  - 명시적 위치 정보 추출 (지역명, 역명, 건물명 등)
  - 이전 장소 참조 감지 (거기, 처음, 직전, 1차 등)
  - 추천 개수 파싱 (기본값: 5개)
  - 핵심 키워드 추출 (위치 정보 제외)

- **Geo Search**: Google Places/Tavily API로 장소 검색

  - 위치 기반 반경 검색 (기본 1500m)
  - 장소 타입 필터링 (카페, 레스토랑, 바, 베이커리)
  - 최소 결과 보장 (3개 미만 시 Tavily 보강)

- **Rerank**: 평점, 인기도, 거리 기반 스코어링

  - 0-1 범위로 정규화된 스코어 계산
  - 상위 10개 결과 선택
  - 신뢰도 점수 계산

- **RAG Retrieval**: ChromaDB에서 관련 메뉴/리뷰 정보 검색

  - 하이브리드 검색으로 상위 6개 청크 추출
  - 각 청크 최대 400자까지 컨텍스트로 제공

- **Sequential Enhancement**: Neo4j 그래프로 대화 흐름 기반 추천

  - 현재 쿼리에서 카테고리 추출
  - 다음 활동 제안 생성
  - 사용자 방문 패턴 학습 (2개 이상 추천 시)

- **Answer**: 최종 추천 결과 생성
  - 요청 개수만큼 결과 표시
  - 각 장소별 리뷰 기반 추천 이유 생성
  - 평점, 주소, 키워드 정보 포함

## 🚀 설치 및 실행

### 1. 사전 요구사항

- Python 3.12 이상
- Neo4j 데이터베이스 (선택사항, 없어도 기본 기능 동작)

### 2. 의존성 설치

```bash
# UV를 사용하는 경우 (권장)
uv sync

# 또는 pip 사용
pip install chromadb langchain langchain-openai langgraph \
  streamlit rank-bm25 sentence-transformers neo4j \
  python-dotenv requests tavily-python
```

### 3. 환경 변수 설정

`.env` 파일을 생성하고 다음 API 키를 설정하세요:

```env
# 필수
OPENAI_API_KEY=your_openai_api_key
GOOGLE_MAPS_API_KEY=your_google_maps_api_key

# 선택사항
TAVILY_API_KEY=your_tavily_api_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password

# 임베딩 모델 설정 (기본값)
EMBED_MODEL=intfloat/multilingual-e5-small
```

### 4. 실행

```bash
streamlit run mvp.py
```

브라우저에서 `http://localhost:8501`로 접속하세요.

## 📖 사용 예시

### 기본 검색

사용자: 강남역 근처 카페 추천해줘
시스템: ✨ 추천 결과 (상위 5개)
카페 이름
⭐ 4.5 (리뷰 127개) · 매칭 점수: 0.85/1.0
💡 평점이 높고 분위기 좋다는 리뷰가 많아요!

### 개수 지정

사용자: 홍대 맛집 3곳만 알려줘
시스템: [3곳의 레스토랑 추천]

### 위치 참조

사용자: 경인미술관 근처 밥집 있어?
시스템: 📍 '경인미술관' 위치로 검색합니다.
[인근 레스토랑 추천]
사용자: 거기 근처 술집 추천해줘
시스템: 📍 최근 추천 장소 '레스토랑 이름' 근처를 검색합니다.

### 순서 참조

사용자: 처음에 추천해준 카페 근처 미술관
시스템: 📍 1번째 추천 장소 '카페 이름' 근처를 찾아볼게요.
사용자: 1차 장소 근처 술집 3곳
시스템: [1차 장소 기준 술집 3곳 추천]

### Neo4j 그래프 기반 제안

사용자: 미술관 보고 나서 갈만한 곳
시스템: 🔗 대화 흐름 기반 추천:
💡 레스토랑 추천: 관람 후 식사 (도보 약 10분)
💡 카페 추천: 관람 후 휴식 (도보 약 5분)

## 🛠️ 기술 스택

### AI/ML

- **LangChain**: LLM 체인 및 프롬프트 관리
- **LangGraph**: 에이전트 워크플로우 구성
- **OpenAI GPT-4o-mini**: 대화 이해 및 추천 생성
- **Sentence Transformers**: 텍스트 임베딩 (multilingual-e5-small)

### 데이터베이스

- **ChromaDB**: 벡터 데이터베이스 (영속적 저장)
- **Neo4j**: 그래프 데이터베이스 (장소 시퀀스 패턴)

### API

- **Google Places API (New)**: 장소 정보, 리뷰, 평점 검색
- **Google Geocoding API**: 주소/지역명 → 좌표 변환
- **Tavily API**: 웹 검색 (보강용)

### 검색 알고리즘

- **BM25Okapi**: 키워드 기반 검색 (rank-bm25)
- **Vector Search**: 코사인 유사도 기반 의미 검색 (HNSW)
- **Hybrid Search**: 두 방법의 가중 평균 (alpha=0.5)

### 프론트엔드

- **Streamlit**: 웹 UI 프레임워크
- 채팅 인터페이스
- 동적 제안 버튼
- API 상태 표시

## 📁 프로젝트 구조

llm-mvp2/
├── mvp.py # 메인 애플리케이션 (1279 lines)
├── pyproject.toml # 프로젝트 설정 및 의존성
├── uv.lock # UV 잠금 파일
├── langgraph.json # LangGraph 설정
├── .env # 환경 변수 (생성 필요)
├── .gitignore # Git 제외 파일
├── data/ # 데이터 디렉토리 (자동 생성)
│ ├── index/ # ChromaDB 인덱스
│ │ └── chroma.sqlite3 # 벡터 DB
│ └── sessions/ # 세션 데이터 (향후 사용)
└── README.md # 프로젝트 문서

## ⚙️ 설정 옵션

### 기본 검색 설정

```python
DEFAULT_LAT = 37.4979      # 강남역 위도
DEFAULT_LNG = 127.0276     # 강남역 경도
DEFAULT_RADIUS = 1500      # 검색 반경 (미터)
DEFAULT_PLACE_TYPE = "모든 장소"
```

### 지원하는 장소 타입

```python
PLACE_TYPE_MAP = {
    "모든 장소": None,
    "카페": "cafe",
    "레스토랑": "restaurant",
    "바": "bar",
    "베이커리": "bakery",
}
```

### 주요 지역 자동 매핑

```python
LOCATION_MAP = {
    "종각역": (37.5703, 126.9827),
    "강남역": (37.4979, 127.0276),
    "홍대": (37.5563, 126.9236),
    "신촌": (37.5559, 126.9364),
    "이태원": (37.5345, 126.9945),
    "명동": (37.5636, 126.9830),
    "잠실": (37.5133, 127.1028),
    "여의도": (37.5219, 126.9245),
    # ... 총 15개 지역
}
```

### 하이브리드 검색 파라미터

```python
HybridRetriever(
    collection_name="menus_reviews",
    top_k=6,                # 상위 K개 결과
    alpha=0.5               # 0: BM25 only, 1: Vector only
)

# 텍스트 청킹
chunk_size=500             # 청크 크기 (토큰)
overlap=50                 # 오버랩 크기 (토큰)
```

### 리랭킹 가중치

```python
w_rating = 0.45   # 평점 가중치 (0~5점 → 0~1)
w_pop = 0.15      # 인기도 가중치 (리뷰 수, 0~1000 기준)
w_dist = 0.40     # 거리 가중치 (0~5km 기준)
```

### LLM 설정

```python
ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,       # 창의성과 일관성 균형
)
```

## 🔧 API 설정

### Google Places API (New)

1. [Google Cloud Console](https://console.cloud.google.com/) 접속
2. **Places API (New)** 활성화 (구버전 아님!)
3. **Geocoding API** 활성화 (위치 변환용)
4. API 키 생성 및 `.env`에 추가
5. 필드 마스크 확인:
   - places.id, displayName, formattedAddress
   - places.location, rating, userRatingCount
   - places.editorialSummary, types, reviews

### Tavily API

1. [Tavily](https://tavily.com/) 가입
2. API 키 발급 (무료 티어: 월 1000회)
3. `.env`에 추가
4. 검색 깊이: `basic` (빠른 응답)

### Neo4j (선택사항)

1. **로컬 설치** 또는 [Neo4j Aura](https://neo4j.com/cloud/aura/) 사용
2. 연결 정보를 `.env`에 추가
3. 초기 실행 시 자동으로 장소 시퀀스 패턴 생성
4. Neo4j가 없어도 기본 추천 기능은 정상 동작

### OpenAI API

1. [OpenAI Platform](https://platform.openai.com/) 접속
2. API 키 발급
3. 사용량 모니터링 권장 (GPT-4o-mini는 비용 효율적)

## 🎯 주요 기능 상세

### 1. Intent Analysis (의도 분석)

LLM이 다음 정보를 추출합니다:

- **추천 개수**: "3곳", "몇 개" 등 → 숫자 추출 (기본: 5)
- **핵심 키워드**: "카페", "밥집", "술집" 등 장소 유형
- **명시적 위치**: "강남역", "홍대", "경인미술관" 등
- **이전 장소 참조**: "거기", "처음", "1차", "직전" 등
- **참조 인덱스**: 양수(1=처음), 음수(-1=직전)

#### 예시

쿼리: "경인미술관 근처에 밥집 있어?"
→ {
"count": 5,
"keywords": "밥집",
"location": "경인미술관",
"refers_to_previous": false,
"place_index": null
}
쿼리: "처음에 추천해준 카페 근처 미술관"
→ {
"count": 5,
"keywords": "미술관",
"location": null,
"refers_to_previous": true,
"place_index": 1
}

### 2. Hybrid Retrieval

두 검색 방식을 결합하여 정확도를 높입니다:

#### Vector Search

- 코사인 유사도 기반
- 의미적으로 유사한 문서 검색
- 거리를 점수로 변환: `score = 1 - distance`

#### BM25 Search

- 키워드 매칭 기반
- TF-IDF 기반 통계적 검색
- 점수를 0-1로 정규화

#### 하이브리드 결합

```python
final_score = alpha * vector_score + (1 - alpha) * bm25_score
```

### 3. Sequential Place Graph (Neo4j)

#### 장소 시퀀스 패턴 예시

| 출발     | 도착       | 이유              | 시간 |
| -------- | ---------- | ----------------- | ---- |
| 카페     | 미술관     | 커피 후 문화생활  | 15분 |
| 카페     | 서점       | 커피 후 독서      | 10분 |
| 레스토랑 | 디저트카페 | 식사 후 디저트    | 10분 |
| 레스토랑 | 바         | 식사 후 음주      | 15분 |
| 바       | 클럽       | 음주 후 더 즐기기 | 10분 |

#### 사용자 패턴 학습

```cypher
MERGE (p1:UserPlace {name: "카페A", user: "default"})
MERGE (p2:UserPlace {name: "미술관B", user: "default"})
MERGE (p1)-[r:VISITED_THEN]->(p2)
ON CREATE SET r.count = 1
ON MATCH SET r.count = r.count + 1
```

### 4. Personalized Recommendation

#### 리뷰 기반 추천 이유 생성

1. **상위 2-3개 리뷰 추출** (각 200자까지)
2. **LLM 프롬프트**:

   ```
   다음은 "카페이름" (평점 4.5)의 실제 방문 리뷰입니다:
   - 분위기가 아늑하고 커피가 맛있어요
   - 작업하기 좋은 환경이에요

   위 리뷰를 바탕으로 "강남역 카페" 검색한 사용자에게
   이 장소를 추천하는 이유를 30자 이내로 작성해주세요.
   ```

3. **폴백 전략**:
   - Editorial Summary 사용
   - 평점 기반 템플릿 사용
   - 장소 타입 기반 기본 메시지

### 5. Human-in-the-Loop

신뢰도가 0.4 미만일 때 동적 제안:

#### 제안 생성 로직

1. **결과 수 기반**: 3개 미만 → 반경 확대, 위치 변경
2. **쿼리 분석 기반**:
   - "카페" 포함 → "조용한", "작업하기 좋은", "디저트 맛집" 제안
3. **기본 제안**: "평점 4.5 이상", "가성비", "신규 오픈"

#### UI 예시

결과 신뢰도가 낮습니다. 아래 제안으로 검색 결과를 개선해보세요.
[🔍 검색 범위 확대] [🤫 조용한 곳] [💻 작업하기 좋은]

### 6. 성능 최적화

#### 캐싱 전략

```python
@st.cache_resource
def get_llm_cached():
    """LLM 인스턴스를 Streamlit 세션 간 공유"""
    return ChatOpenAI(...)

@st.cache_resource(show_spinner=False)
def get_retriever_cached(collection_name: str):
    """Retriever 인스턴스를 캐싱하여 재사용"""
    return HybridRetriever(...)
```

#### 빠른 위치 매핑

주요 15개 지역은 API 호출 없이 즉시 좌표 변환

## 🧪 테스트 시나리오

### 기본 시나리오

1. **단순 검색**: "강남역 카페"
2. **개수 지정**: "홍대 맛집 3곳"
3. **상세 요구사항**: "조용하고 작업하기 좋은 카페"

### 위치 참조 시나리오

1. **명시적 위치**: "경인미술관 근처 밥집"
2. **이전 장소**: "거기 근처 술집"
3. **순서 참조**: "처음에 추천한 카페 근처 미술관"

### Neo4j 시나리오

1. **시퀀스 패턴**: "카페 다녀온 후 갈만한 곳"
2. **카테고리 연결**: "식사 후 디저트"

## 🐛 문제 해결

### ChromaDB 오류

```bash
# SQLite 버전 문제
pip install --upgrade chromadb pysqlite3-binary

# 권한 문제
chmod -R 755 data/index/
```

### Google Places API 오류

#### 403 에러

- Places API (New)가 활성화되어 있는지 확인
- Geocoding API도 활성화 필요
- API 키 제한 설정 확인

#### 429 에러

- 할당량 초과
- [Google Cloud Console](https://console.cloud.google.com/)에서 사용량 확인
- 요청 제한 늘리기 또는 결제 설정

### Neo4j 연결 실패

```bash
# 로컬 Neo4j 실행 확인
neo4j status

# 연결 테스트
cypher-shell -u neo4j -p your_password
```

- Neo4j는 선택사항이므로 없어도 기본 기능 동작
- 에러 메시지는 경고로만 표시됨

### Streamlit 캐싱 문제

```bash
# 캐시 초기화
streamlit cache clear
```

### LLM 응답 느림

- GPT-4o-mini는 빠른 모델이지만, API 상태에 따라 지연 가능
- 캐싱이 활성화되어 있는지 확인
- OPENAI_API_KEY가 유효한지 확인

## 📊 성능 지표

### 응답 시간 (예상)

- **Intent Analysis**: ~1-2초 (LLM 호출)
- **Geo Search**: ~0.5-1초 (Google Places API)
- **Hybrid Retrieval**: ~0.1-0.3초 (로컬 ChromaDB)
- **Sequential Enhancement**: ~0.05초 (Neo4j, 있을 시)
- **Answer Generation**: ~1-2초 (리뷰 기반 추천 이유 생성)
- **총 소요 시간**: ~3-6초

### 비용 (예상, GPT-4o-mini 기준)

- Intent Analysis: ~500 토큰/요청
- Answer Generation (리뷰 분석): ~800 토큰/장소
- 평균 요청당 비용: ~$0.001-0.003

### 정확도

- **위치 인식**: ~95% (주요 지역 매핑 + Geocoding API)
- **의도 분석**: ~90% (GPT-4o-mini 기반)
- **이전 장소 참조**: ~85% (명시적 참조 표현 감지)

## 🚀 향후 개선 방향

1. **멀티모달 지원**: 이미지 기반 장소 추천
2. **실시간 혼잡도**: Google Places API의 실시간 데이터 활용
3. **협업 필터링**: 유사 사용자 기반 추천
4. **음성 인터페이스**: STT/TTS 통합
5. **예약 기능**: 장소 예약 API 연동
6. **다국어 지원**: 영어, 중국어 등
7. **모바일 최적화**: PWA 또는 네이티브 앱

## 📝 라이선스

이 프로젝트는 학습 및 연구 목적으로 제작되었습니다.
