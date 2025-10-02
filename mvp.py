from __future__ import annotations
import os
import io
import json
import time
import math
import uuid
import shutil
import typing as T
from dataclasses import dataclass

import requests
import numpy as np
import streamlit as st
from dotenv import load_dotenv

# ────────────────────────────────────────────────────────────────
# Optional heavy imports guarded
# ────────────────────────────────────────────────────────────────
try:
    from langgraph.graph import StateGraph, END
    from langgraph.types import Send
except Exception:
    StateGraph = None  # type: ignore
    END = None  # type: ignore
    Send = None  # type: ignore

# LLM for recommendation generation
try:
    from langchain_openai import ChatOpenAI
except Exception:
    ChatOpenAI = None  # type: ignore

try:
    import chromadb
    from chromadb.utils import embedding_functions
except Exception:
    chromadb = None  # type: ignore

try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None  # type: ignore

# ────────────────────────────────────────────────────────────────
# Config & Globals
# ────────────────────────────────────────────────────────────────
load_dotenv()
API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")


# LLM caching
@st.cache_resource
def get_llm_cached():
    """LLM 인스턴스 반환 및 캐싱"""
    if ChatOpenAI and OPENAI_API_KEY:
        try:
            return ChatOpenAI(
                model="gpt-4o-mini",
                api_key=OPENAI_API_KEY,
                temperature=0.7,
            )
        except Exception as e:
            st.warning(f"⚠️ LLM 초기화 실패: {e}")
            return None
    return None


def get_llm():
    """호환성 유지를 위한 래퍼"""
    return get_llm_cached()


APP_DIR = os.path.abspath(".")
DATA_DIR = os.path.join(APP_DIR, "data")
INDEX_DIR = os.path.join(DATA_DIR, "index")
SESS_DIR = os.path.join(DATA_DIR, "sessions")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)
os.makedirs(SESS_DIR, exist_ok=True)

# Embedding model: multilingual small (good for ko/en)
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")


# ────────────────────────────────────────────────────────────────
# Utilities: Embedding, Chroma, BM25
# ────────────────────────────────────────────────────────────────
@dataclass
class RetrievedChunk:
    text: str
    score: float
    meta: T.Dict[str, T.Any]


def get_embedding_fn():
    """Return a callable(texts: list[str]) -> list[vector] using sentence-transformers via chromadb.
    Falls back to a trivial encoder if sentence-transformers unavailable.
    """
    if chromadb is None:
        st.warning("Chroma 미설치: RAG 비활성(간이 동작). pip install chromadb")
        return lambda xs: [np.zeros(384, dtype=np.float32) for _ in xs]
    try:
        emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL_NAME
        )

        # Wrap to return list[np.ndarray]
        def _enc(xs: T.List[str]):
            return [np.array(v, dtype=np.float32) for v in emb_fn(xs)]

        return _enc
    except Exception as e:
        st.warning(f"임베딩 초기화 실패: {e}")
        return lambda xs: [np.zeros(384, dtype=np.float32) for _ in xs]


def ensure_chroma_collection(name: str = "menus_reviews"):
    if chromadb is None:
        return None
    client = chromadb.PersistentClient(path=INDEX_DIR)
    emb = get_embedding_fn()
    try:
        col = client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )
    except Exception:
        # for some versions, metadata must be passed at creation only
        col = client.get_or_create_collection(name=name)
    col._embedding_function = lambda x: [v.tolist() for v in emb(x)]  # type: ignore[attr-defined]
    return col


def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> T.List[str]:
    tokens = text.split()
    chunks = []
    i = 0
    while i < len(tokens):
        chunk = tokens[i : i + chunk_size]
        chunks.append(" ".join(chunk))
        i += max(1, chunk_size - overlap)
    return chunks


def build_bm25(corpus: T.List[str]):
    if BM25Okapi is None or not corpus:
        return None
    tokenized = [doc.split() for doc in corpus]
    return BM25Okapi(tokenized)


# ────────────────────────────────────────────────────────────────
# Google Places
# ────────────────────────────────────────────────────────────────
PLACES_SEARCH_URL = "https://places.googleapis.com/v1/places:searchText"
FIELD_MASK = ",".join(
    [
        "places.id",
        "places.displayName",
        "places.formattedAddress",
        "places.location",
        "places.rating",
        "places.userRatingCount",
        "places.editorialSummary",
        "places.types",
        "places.reviews",
    ]
)

PLACE_TYPE_MAP = {
    "모든 장소": None,
    "카페": "cafe",
    "레스토랑": "restaurant",
    "바": "bar",
    "베이커리": "bakery",
}


def google_text_search(
    query: str, lat: float, lng: float, radius_m: int = 1500, included_type: str = None
):
    if not API_KEY:
        return []
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": API_KEY,
        "X-Goog-FieldMask": FIELD_MASK,
    }
    body = {
        "textQuery": query,
        "locationBias": {
            "circle": {
                "center": {"latitude": lat, "longitude": lng},
                "radius": radius_m,
            }
        },
        "languageCode": "ko",
        "includedType": included_type,
        "maxResultCount": 20,
        "rankPreference": "DISTANCE",
    }
    try:
        r = requests.post(
            PLACES_SEARCH_URL, headers=headers, data=json.dumps(body), timeout=15
        )
        r.raise_for_status()
        return r.json().get("places", [])
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 403:
            st.warning(
                "⚠️ Google Places API 키가 유효하지 않거나 권한이 없습니다. Places API (New)를 활성화하세요."
            )
        elif e.response.status_code == 429:
            st.warning("⚠️ API 할당량을 초과했습니다.")
        else:
            st.warning(f"⚠️ API 에러: {e}")
        return []
    except Exception as e:
        st.warning(f"⚠️ Google Places 검색 실패: {e}")
        return []


def tavily_search(query: str, max_results: int = 5):
    """TAVILY API를 사용하여 웹 검색"""
    if not TAVILY_API_KEY:
        return []

    try:
        url = "https://api.tavily.com/search"
        headers = {"Content-Type": "application/json"}
        body = {
            "api_key": TAVILY_API_KEY,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": True,
            "include_domains": [],
            "exclude_domains": [],
        }

        r = requests.post(url, headers=headers, json=body, timeout=15)
        r.raise_for_status()

        results = r.json()

        # TAVILY 결과를 Google Places 형식과 유사하게 변환
        places = []
        for item in results.get("results", []):
            place = {
                "displayName": {"text": item.get("title", "")},
                "formattedAddress": item.get("url", ""),
                "rating": 0.0,  # TAVILY does not provide ratings
                "userRatingCount": 0,
                "editorialSummary": {"text": item.get("content", "")[:200]},
                "types": ["web_result"],
                "_source": "tavily",
            }
            places.append(place)

        return places

    except Exception as e:
        st.warning(f"⚠️ TAVILY 검색 실패: {e}")
        return []


# ────────────────────────────────────────────────────────────────
# RAG: Hybrid Retrieval (BM25 × Vector)
# ────────────────────────────────────────────────────────────────
@dataclass
class HybridRetriever:
    collection_name: str = "menus_reviews"
    top_k: int = 6
    alpha: float = 0.5  # 0: pure BM25, 1: pure Vector

    def __post_init__(self):
        self.col = ensure_chroma_collection(self.collection_name)
        self._bm25 = None
        self._bm25_corpus = None

    def rebuild_bm25(self):
        if self.col is None:
            return
        # pull all docs
        try:
            all_ids = self.col.get()["ids"]  # type: ignore
            if not all_ids:
                return
            res = self.col.get(ids=all_ids, include=["documents"])  # type: ignore
            corpus = res.get("documents", [])
            self._bm25 = build_bm25(corpus)
            self._bm25_corpus = corpus
        except Exception:
            pass

    def add_texts(self, texts: T.List[str], metadatas: T.Optional[T.List[dict]] = None):
        if self.col is None:
            return
        ids = [str(uuid.uuid4()) for _ in texts]
        self.col.add(documents=texts, metadatas=metadatas or [{} for _ in texts], ids=ids)  # type: ignore
        self.rebuild_bm25()

    def hybrid_search(self, query: str) -> T.List[RetrievedChunk]:
        if self.col is None:
            return []
        # Vector search via Chroma
        try:
            vec = self.col.query(query_texts=[query], n_results=self.top_k)  # type: ignore
            v_docs = vec.get("documents", [[]])[0]
            v_metas = vec.get("metadatas", [[]])[0]
            v_scores = vec.get("distances", [[]])[0]
            v_items = []
            for d, m, dist in zip(v_docs, v_metas, v_scores):
                # Convert cosine distance(0 good) to score(1 good)
                score = 1.0 - float(dist)
                v_items.append(RetrievedChunk(text=d, score=score, meta=m))
        except Exception:
            v_items = []

        # BM25
        b_items: T.List[RetrievedChunk] = []
        if self._bm25 is None:
            self.rebuild_bm25()
        if self._bm25 is not None and self._bm25_corpus:
            tokenized_query = query.split()
            scores = self._bm25.get_scores(tokenized_query)  # type: ignore
            ranks = np.argsort(scores)[::-1][: self.top_k]
            for idx in ranks:
                b_items.append(
                    RetrievedChunk(
                        text=self._bm25_corpus[idx], score=float(scores[idx]), meta={}
                    )
                )
            # Normalize BM25 scores to 0~1
            if b_items:
                mx = max(x.score for x in b_items) or 1.0
                b_items = [
                    RetrievedChunk(text=x.text, score=(x.score / mx), meta=x.meta)
                    for x in b_items
                ]

        # Merge
        merged: T.Dict[str, RetrievedChunk] = {}
        for item in v_items:
            merged[item.text] = item
        for item in b_items:
            if item.text in merged:
                merged[item.text].score = (
                    self.alpha * merged[item.text].score + (1 - self.alpha) * item.score
                )
            else:
                merged[item.text] = item
        items = sorted(merged.values(), key=lambda x: x.score, reverse=True)[
            : self.top_k
        ]
        return items


# Retriever 캐싱 추가
@st.cache_resource(show_spinner=False)
def get_retriever_cached(collection_name: str = "menus_reviews"):
    """Retriever 인스턴스 캐싱"""
    return HybridRetriever(collection_name, top_k=6, alpha=0.5)


# ────────────────────────────────────────────────────────────────
# Neo4j Sequential Place Graph (장소 연결 그래프)
# ────────────────────────────────────────────────────────────────
try:
    from neo4j import GraphDatabase

    NEO4J_AVAILABLE = True
except Exception:
    NEO4J_AVAILABLE = False

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")


class SequentialPlaceGraph:
    """대화 맥락 기반 장소 연결 그래프"""

    def __init__(self, uri: str, username: str, password: str):
        if not NEO4J_AVAILABLE or not uri:
            self.driver = None
            return
        try:
            self.driver = GraphDatabase.driver(uri, auth=(username, password))
            self._initialize_place_sequences()
        except Exception as e:
            st.warning(f"Neo4j 연결 실패: {e}")
            self.driver = None

    def _initialize_place_sequences(self):
        """일반적인 장소 시퀀스 패턴 구축"""
        if not self.driver:
            return

        # 장소 카테고리와 일반적인 연결 패턴
        place_sequences = [
            # 카페 → 문화/쇼핑
            {
                "from": "카페",
                "to": "미술관",
                "reason": "커피 후 문화생활",
                "time_min": 15,
            },
            {"from": "카페", "to": "서점", "reason": "커피 후 독서", "time_min": 10},
            {"from": "카페", "to": "공원", "reason": "커피 후 산책", "time_min": 5},
            # 문화 → 식사/음료
            {
                "from": "미술관",
                "to": "레스토랑",
                "reason": "관람 후 식사",
                "time_min": 10,
            },
            {"from": "미술관", "to": "카페", "reason": "관람 후 휴식", "time_min": 5},
            {"from": "서점", "to": "카페", "reason": "독서 후 커피", "time_min": 5},
            # 식사 → 디저트/술
            {
                "from": "레스토랑",
                "to": "디저트카페",
                "reason": "식사 후 디저트",
                "time_min": 10,
            },
            {"from": "레스토랑", "to": "바", "reason": "식사 후 음주", "time_min": 15},
            {
                "from": "레스토랑",
                "to": "공원",
                "reason": "식사 후 산책",
                "time_min": 10,
            },
            # 술 → 다음 활동
            {"from": "바", "to": "클럽", "reason": "음주 후 더 즐기기", "time_min": 10},
            {"from": "바", "to": "편의점", "reason": "해장용품", "time_min": 5},
        ]

        with self.driver.session() as session:
            for seq in place_sequences:
                session.run(
                    """
                    MERGE (from:PlaceCategory {name: $from_name})
                    MERGE (to:PlaceCategory {name: $to_name})
                    MERGE (from)-[:NEXT_ACTIVITY {
                        reason: $reason,
                        typical_time_min: $time_min
                    }]->(to)
                    """,
                    from_name=seq["from"],
                    to_name=seq["to"],
                    reason=seq["reason"],
                    time_min=seq["time_min"],
                )

    def add_user_sequence(self, place1: dict, place2: dict, user_id: str = "default"):
        """사용자의 실제 방문 시퀀스 기록"""
        if not self.driver:
            return

        name1 = (place1.get("displayName") or {}).get("text", "")
        name2 = (place2.get("displayName") or {}).get("text", "")

        if not name1 or not name2:
            return

        with self.driver.session() as session:
            session.run(
                """
                MERGE (p1:UserPlace {name: $name1, user: $user_id})
                MERGE (p2:UserPlace {name: $name2, user: $user_id})
                MERGE (p1)-[r:VISITED_THEN]->(p2)
                ON CREATE SET r.count = 1, r.created = timestamp()
                ON MATCH SET r.count = r.count + 1, r.updated = timestamp()
                """,
                name1=name1,
                name2=name2,
                user_id=user_id,
            )

    def find_next_places_by_keywords(self, query: str, llm) -> list:
        """쿼리 키워드 기반 다음 갈 장소 추천"""
        if not self.driver:
            return []

        # LLM으로 현재 활동 카테고리 추출
        current_category = self._extract_category(query, llm)

        if not current_category:
            return []

        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (from:PlaceCategory {name: $category})-[r:NEXT_ACTIVITY]->(to:PlaceCategory)
                RETURN to.name as next_place, r.reason as reason, r.typical_time_min as time_min
                ORDER BY r.typical_time_min
                LIMIT 5
                """,
                category=current_category,
            )

            return [
                {
                    "category": record["next_place"],
                    "reason": record["reason"],
                    "time": record["time_min"],
                }
                for record in result
            ]

    def _extract_category(self, query: str, llm) -> str:
        """쿼리에서 장소 카테고리 추출"""
        # 간단한 키워드 매칭
        category_map = {
            "카페": ["카페", "커피", "coffee", "cafe"],
            "미술관": ["미술관", "박물관", "전시", "갤러리"],
            "서점": ["서점", "책방", "북카페"],
            "레스토랑": ["밥", "식사", "음식점", "레스토랑"],
            "바": ["술", "바", "맥주", "와인"],
            "공원": ["공원", "산책"],
            "디저트카페": ["디저트", "케이크", "빵집"],
        }

        query_lower = query.lower()
        for category, keywords in category_map.items():
            if any(kw in query_lower for kw in keywords):
                return category

        # LLM으로 추출
        if llm:
            try:
                prompt = f"""다음 쿼리를 분석해서 장소 카테고리를 하나만 선택하세요:
"{query}"

선택지: 카페, 미술관, 서점, 레스토랑, 바, 공원, 디저트카페

답변은 카테고리 이름만 출력하세요."""

                response = llm.invoke(prompt)
                return response.content.strip()
            except Exception:
                pass

        return ""

    def get_conversation_suggestions(
        self, last_places: list, current_query: str, llm
    ) -> list:
        """대화 맥락 기반 추천"""
        if not self.driver or not last_places:
            return []

        # 현재 쿼리 분석
        current_category = self._extract_category(current_query, llm)

        suggestions = []

        # 1. 이전 장소 기반 다음 활동 추천
        if current_category:
            next_places = self.find_next_places_by_keywords(current_query, llm)
            for place in next_places:
                suggestions.append(
                    {
                        "type": "sequential",
                        "text": f"💡 {place['category']} 추천: {place['reason']} (도보 약 {place['time']}분)",
                        "category": place["category"],
                    }
                )

        return suggestions

    def close(self):
        if self.driver:
            self.driver.close()


# Graph 인스턴스
_seq_graph_instance = None


def get_sequential_graph():
    """Sequential Place Graph 싱글톤"""
    global _seq_graph_instance
    if _seq_graph_instance is None and NEO4J_URI:
        _seq_graph_instance = SequentialPlaceGraph(
            NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD
        )
    return _seq_graph_instance


# ────────────────────────────────────────────────────────────────
# LangGraph State + Simple Policy
# ────────────────────────────────────────────────────────────────
@dataclass
class AgentState:
    query: str
    lat: float
    lng: float
    radius_m: int
    place_type: str
    requested_count: int
    places: T.List[dict]
    rag_context: str
    answer: str
    confidence: float


def geocode_location(location_name: str) -> tuple:
    """위치 이름을 좌표로 변환 (Google Geocoding API 또는 간단한 매핑)"""
    # 주요 위치 매핑 (속도 개선)
    LOCATION_MAP = {
        "종각역": (37.5703, 126.9827),
        "종각": (37.5703, 126.9827),
        "강남역": (37.4979, 127.0276),
        "강남": (37.4979, 127.0276),
        "홍대": (37.5563, 126.9236),
        "홍대입구역": (37.5563, 126.9236),
        "신촌": (37.5559, 126.9364),
        "이태원": (37.5345, 126.9945),
        "명동": (37.5636, 126.9830),
        "잠실": (37.5133, 127.1028),
        "여의도": (37.5219, 126.9245),
        "압구정": (37.5272, 127.0286),
        "역삼": (37.5003, 127.0366),
        "선릉": (37.5044, 127.0492),
        "삼성": (37.5088, 127.0632),
        "건대": (37.5403, 127.0698),
        "시청": (37.5663, 126.9779),
        "광화문": (37.5720, 126.9769),
        "을지로": (37.5664, 126.9910),
    }

    # 매핑에서 찾기
    for key, coords in LOCATION_MAP.items():
        if key in location_name:
            return coords

    # 매핑에 없으면 Google Geocoding API 사용
    if API_KEY:
        try:
            geocode_url = "https://maps.googleapis.com/maps/api/geocode/json"
            params = {
                "address": location_name,
                "key": API_KEY,
                "region": "kr",
                "language": "ko",
            }
            r = requests.get(geocode_url, params=params, timeout=10)
            r.raise_for_status()
            results = r.json().get("results", [])
            if results:
                location = results[0]["geometry"]["location"]
                return (location["lat"], location["lng"])
        except Exception as e:
            st.warning(f"⚠️ 위치 검색 실패: {e}")

    # 찾지 못하면 None 반환
    return None


def node_intent(state: AgentState):
    """LLM을 사용해 사용자 쿼리에서 의도와 개수, 위치 참조를 추출"""
    llm = get_llm()

    if llm:
        try:
            # 이전 대화 히스토리
            chat_history = ""
            if "chat" in st.session_state and len(st.session_state.chat) > 1:
                recent_chats = st.session_state.chat[-4:]  # 최근 4개 대화
                chat_history = "\n".join(
                    [f"{c['role']}: {c['content'][:100]}" for c in recent_chats]
                )

            # 전체 추천 이력 정보
            recommendation_history_info = ""
            if (
                "recommendation_history" in st.session_state
                and st.session_state.recommendation_history
            ):
                recommendation_history_info = "\n추천 이력 (시간순):\n"
                for idx, rec in enumerate(st.session_state.recommendation_history, 1):
                    # 각 추천의 대표 장소 1개만 표시
                    if rec.get("places"):
                        place = rec["places"][0]
                        name = (place.get("displayName") or {}).get("text", "이름 없음")
                        lat = place.get("location", {}).get("latitude", 0)
                        lng = place.get("location", {}).get("longitude", 0)
                        query = rec.get("query", "")
                        recommendation_history_info += f"{idx}. [{query}] → {name} (위도: {lat:.4f}, 경도: {lng:.4f})\n"

            prompt = f"""사용자 쿼리: "{state.query}"

최근 대화:
{chat_history if chat_history else "없음"}
{recommendation_history_info if recommendation_history_info else ""}

위 쿼리를 분석하여 다음 정보를 JSON 형식으로 추출해주세요:
1. 추천 장소 개수 (명시되지 않으면 5)
2. 핵심 검색어 (위치 정보 제외, 장소 유형만)
3. 명시적 위치 정보 (지역명, 동네명, 역명, 특정 장소명 등. 없으면 null)
4. 이전 장소 참조 여부 (명시적 위치 정보가 없고 "거기", "처음", "첫 번째", "두 번째", "직전", "1차", "2차" 같은 참조 표현만 있을 때만 true)
5. 참조하는 장소 번호 (1=처음, 2=두 번째, -1=직전(가장 최근), -2=그 전. 애매하면 null)

**중요 규칙**: 
- **모든 지역명, 동네명, 역명, 특정 장소명(미술관, 공원, 건물명 등)은 location에 추출하고 keywords에서는 제외**
- **"~근처", "~에서", "~주변" 같은 표현이 있으면 무조건 명시적 위치가 있는 것**
- 위치 예시: "강남역", "홍대", "을지로", "이태원", "명동", "경인미술관", "서울공예박물관", "남산타워" 등
- 장소 유형만 keywords로 추출: "카페", "밥집", "술집", "레스토랑", "미술관" 등

**예시**:
- "강남역 카페 2곳 추천" → {{"count": 2, "keywords": "카페", "location": "강남역", "refers_to_previous": false, "place_index": null}}
- "을지로 술집 추천해줬" → {{"count": 5, "keywords": "술집", "location": "을지로", "refers_to_previous": false, "place_index": null}}
- "경인미술관 근처에 밥집 있어?" → {{"count": 5, "keywords": "밥집", "location": "경인미술관", "refers_to_previous": false, "place_index": null}}
- "서울공예박물관 주변 카페" → {{"count": 5, "keywords": "카페", "location": "서울공예박물관", "refers_to_previous": false, "place_index": null}}
- "남산타워에서 저녁 먹을 곳" → {{"count": 5, "keywords": "저녁 레스토랑", "location": "남산타워", "refers_to_previous": false, "place_index": null}}
- "처음에 추천해준 카페 근처 미술관" → {{"count": 5, "keywords": "미술관", "location": null, "refers_to_previous": true, "place_index": 1}}
- "직전 장소 근처 술집" → {{"count": 5, "keywords": "술집", "location": null, "refers_to_previous": true, "place_index": -1}}
- "거기 근처 카페" → {{"count": 5, "keywords": "카페", "location": null, "refers_to_previous": true, "place_index": -1}}
- "1차 장소 근처 술집 3곳" → {{"count": 3, "keywords": "술집", "location": null, "refers_to_previous": true, "place_index": 1}}

JSON만 출력하세요:"""

            response = llm.invoke(prompt)
            result = response.content.strip()

            # JSON parsing
            import re

            json_match = re.search(r"\{.*\}", result, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())

                # 디버깅: LLM이 추출한 내용 확인
                st.sidebar.json({"LLM 추출 결과": parsed})

                state.requested_count = parsed.get("count", 5)

                # 명시적 위치 정보 처리
                location_name = parsed.get("location")
                if location_name:
                    coords = geocode_location(location_name)
                    if coords:
                        state.lat, state.lng = coords
                        st.info(
                            f"📍 '{location_name}' 위치로 검색합니다. (위도: {state.lat:.4f}, 경도: {state.lng:.4f})"
                        )
                    else:
                        st.warning(
                            f"⚠️ '{location_name}' 위치를 찾을 수 없어 기본 위치로 검색합니다."
                        )

                # 이전 장소 참조 처리 (명시적 위치가 없을 때만)
                elif parsed.get("refers_to_previous"):
                    rec_history = st.session_state.get("recommendation_history", [])
                    if rec_history:
                        place_idx_raw = parsed.get("place_index")

                        # 인덱스 처리: 1-based 양수 또는 음수
                        if place_idx_raw is not None:
                            if place_idx_raw > 0:
                                # 양수: 처음부터 세기
                                history_idx = place_idx_raw - 1
                            else:
                                # 음수: 최근부터 세기
                                history_idx = place_idx_raw

                            try:
                                ref_rec = rec_history[history_idx]
                                if ref_rec.get("places"):
                                    ref_place = ref_rec["places"][0]
                                    ref_loc = ref_place.get("location", {})
                                    if ref_loc:
                                        state.lat = ref_loc.get("latitude", state.lat)
                                        state.lng = ref_loc.get("longitude", state.lng)
                                        ref_name = (
                                            ref_place.get("displayName") or {}
                                        ).get("text", "?")
                                        ref_query = ref_rec.get("query", "")
                                        order_text = (
                                            f"{place_idx_raw}번째"
                                            if place_idx_raw > 0
                                            else "직전"
                                        )
                                        st.info(
                                            f"📍 {order_text} 추천 장소 '{ref_name}' 근처를 찾아볼게요."
                                        )
                            except IndexError:
                                st.warning(
                                    "⚠️ 해당 순서의 추천 이력이 없습니다. 가장 최근 장소를 사용합니다."
                                )
                                # 가장 최근 장소 사용
                                if rec_history:
                                    ref_rec = rec_history[-1]
                                    if ref_rec.get("places"):
                                        ref_place = ref_rec["places"][0]
                                        ref_loc = ref_place.get("location", {})
                                        if ref_loc:
                                            state.lat = ref_loc.get(
                                                "latitude", state.lat
                                            )
                                            state.lng = ref_loc.get(
                                                "longitude", state.lng
                                            )
                        else:
                            # place_index가 None이면 가장 최근 장소 사용
                            ref_rec = rec_history[-1]
                            if ref_rec.get("places"):
                                ref_place = ref_rec["places"][0]
                                ref_loc = ref_place.get("location", {})
                                if ref_loc:
                                    state.lat = ref_loc.get("latitude", state.lat)
                                    state.lng = ref_loc.get("longitude", state.lng)
                                    ref_name = (ref_place.get("displayName") or {}).get(
                                        "text", "?"
                                    )
                                    st.info(
                                        f"📍 최근 추천 장소 '{ref_name}' 근처를 검색합니다."
                                    )

                # 쿼리 업데이트 (핵심 키워드)
                keywords = parsed.get("keywords", "")
                if keywords:
                    state.query = keywords
            else:
                state.requested_count = 5
        except Exception as e:
            # 에러 시 기본값
            state.requested_count = 5
            st.warning(f"⚠️ 쿼리 분석 중 오류: {e}")
    else:
        # LLM 없으면 기본값
        state.requested_count = 5

    return state


def node_geo_search(state: AgentState):
    q = state.query
    included_type = PLACE_TYPE_MAP.get(state.place_type or "모든 장소")

    places = (
        google_text_search(
            q,
            state.lat,
            state.lng,
            radius_m=state.radius_m,
            included_type=included_type,
        )
        if API_KEY
        else []
    )

    MINIMUM_RESULTS = 3
    if len(places) < MINIMUM_RESULTS and TAVILY_API_KEY:
        st.info(f"🔍 인근 결과가 적어 웹 검색 보강(Tavily) 수행...")
        places.extend(tavily_search(q, max_results=5) or [])

    state.places = places
    return state


from typing import Dict, Any


def simple_place_score(place: Dict[str, Any], *_args, **_kwargs) -> float:
    rating = float(place.get("rating", 0.0))  # 0~5
    popularity = float(place.get("userRatingCount", 0))  # 정수 → 0~1 정규화
    distance_km = float(place.get("distance_km", 0.0))  # 있으면 활용 (아니면 0)

    # popularity 정규화(러프): 0~1000 기준 캡
    pop_norm = min(popularity / 1000.0, 1.0)

    # 낮을수록 좋은 거리
    dist_component = (
        max(0.0, 1.0 - min(distance_km / 5.0, 1.0)) if distance_km > 0 else 0.5
    )

    # 가중치(거리 중심)
    w_rating, w_pop, w_dist = 0.45, 0.15, 0.40

    base = w_rating * (rating / 5.0) + w_pop * pop_norm + w_dist * dist_component
    return max(0.0, min(base, 1.0))


def node_rerank(state: AgentState):
    scored = []
    for p in state.places or []:
        s = simple_place_score(p)
        p["_score"] = round(float(s), 4)
        scored.append(p)
    scored.sort(key=lambda x: x.get("_score", 0.0), reverse=True)
    state.places = scored[:10]
    # Confidence: crude — number of results & top score
    top = state.places[0]["_score"] if state.places else 0.0
    count = len(state.places)
    state.confidence = min(1.0, 0.5 * top + 0.05 * count)
    return state


def generate_recommendation_reason(
    place: dict, query: str, user_prefs: dict, llm, use_llm: bool = False
) -> str:
    """리뷰 기반으로 추천 이유 생성"""

    # 1. 리뷰가 있으면 LLM으로 분석해서 추천 이유 생성
    reviews = place.get("reviews", [])
    if reviews and llm and use_llm:
        try:
            # 상위 2-3개 리뷰 텍스트 추출
            review_texts = []
            for review in reviews[:3]:
                text = review.get("text", {})
                if isinstance(text, dict):
                    review_text = text.get("text", "")
                else:
                    review_text = str(text)

                if review_text:
                    review_texts.append(review_text[:200])  # 각 리뷰 200자까지

            if review_texts:
                name = (place.get("displayName") or {}).get("text", "이름 없음")
                rating = place.get("rating", "-")

                prompt = f"""다음은 "{name}" (평점 {rating})의 실제 방문 리뷰입니다:

{chr(10).join(f"- {r}" for r in review_texts)}

위 리뷰를 바탕으로 "{query}" 검색한 사용자에게 이 장소를 추천하는 이유를 친근하고 자연스러운 한 문장으로 작성해주세요.
- 반말체("~예요", "~에요") 사용
- 리뷰에서 언급된 구체적인 장점 포함
- 30자 이내로 간결하게

추천 이유:"""

                response = llm.invoke(prompt)
                reason = response.content.strip()
                if reason:
                    return reason
        except Exception as e:
            pass  # 실패하면 다음 방법으로

    # 2. editorialSummary가 있으면 사용
    editorial = place.get("editorialSummary", {})
    if isinstance(editorial, dict):
        editorial_text = editorial.get("text", "")
        if editorial_text:
            return editorial_text

    # 3. 템플릿 기반 폴백 (LLM 없을 때)
    if not use_llm or not llm:
        rating = place.get("rating", 0)
        urc = place.get("userRatingCount", 0)
        types = place.get("types", [])

        # 평점 기반 추천 이유 (부드럽고 친절한 톤)
        if rating >= 4.5:
            reason = f"평점 {rating}점에 리뷰 {urc}개가 달린 인기 장소예요. 많은 분들이 좋아하시는 곳이에요!"
        elif rating >= 4.0:
            reason = f"평점 {rating}점으로 평가가 좋은 곳이에요. 만족하실 거예요!"
        elif urc > 100:
            reason = (
                f"{urc}명 이상이 다녀간 검증된 장소예요. 안심하고 방문하셔도 좋아요."
            )
        elif rating > 0:
            reason = (
                f"평점 {rating}점의 장소예요. 한번 방문해보시는 것도 좋을 것 같아요!"
            )
        else:
            # 장소 타입 기반
            type_map = {
                "cafe": "분위기 좋은 카페",
                "restaurant": "맛있는 레스토랑",
                "bar": "분위기 있는 바",
                "bakery": "향긋한 베이커리",
                "museum": "문화생활을 즐길 수 있는 곳",
                "park": "산책하기 좋은 공원",
                "shopping_mall": "쇼핑하기 좋은 곳",
                "book_store": "책을 즐길 수 있는 서점",
            }
            found = False
            for t in types:
                if t in type_map:
                    reason = f"{type_map[t]}이에요. '{query}' 찾으시는 분께 딱 맞을 것 같아요!"
                    found = True
                    break
            if not found:
                reason = f"'{query}' 관련해서 추천드리는 장소예요. 한번 가보시면 좋을 것 같아요!"

        return reason

    # 4. 최종 폴백
    return f"'{query}' 검색에 적합한 장소예요!"


def node_retrieve_rag(state: AgentState, retriever: HybridRetriever):
    # Use query (without geo) to fetch menu/review context
    hits = retriever.hybrid_search(state.query)
    ctx = "\n\n".join(f"• {h.text[:400]}" for h in hits)
    state.rag_context = ctx
    return state


def node_sequential_enhance(state: AgentState):
    """대화 맥락 기반 장소 연결 추천"""
    seq_graph = get_sequential_graph()
    if not seq_graph or not seq_graph.driver:
        return state

    llm = get_llm()

    # 이전 대화에서 추천한 장소들 가져오기
    last_places = st.session_state.get("last_places", [])

    # 대화 맥락 기반 제안
    suggestions = seq_graph.get_conversation_suggestions(last_places, state.query, llm)

    if suggestions:
        suggestion_text = ["\n🔗 **대화 흐름 기반 추천**:"]
        for sug in suggestions:
            suggestion_text.append(sug["text"])

        state.rag_context = state.rag_context + "\n" + "\n".join(suggestion_text)

    # 사용자 방문 패턴 학습 (선택적)
    if len(last_places) >= 2:
        seq_graph.add_user_sequence(last_places[-2], last_places[-1])

    return state


def node_answer(state: AgentState):
    # Compose final answer using simple template with LLM-enhanced reasons

    # 요청된 개수만큼만 표시
    display_count = min(state.requested_count, len(state.places))
    display_places = state.places[:display_count]

    lines = []
    if display_places:
        lines.append(f"✨ **추천 결과 (상위 {display_count}개)**\n")

        # 리뷰 기반 추천 이유 생성을 위해 LLM 사용 (기본 활성화)
        llm = get_llm()

        # 사용자 선호 정보
        user_prefs = {
            "location": f"위도 {state.lat}, 경도 {state.lng}",
            "radius_m": state.radius_m,
        }

        for idx, p in enumerate(display_places, 1):
            name = (p.get("displayName") or {}).get("text", "이름 없음")
            addr = p.get("formattedAddress", "")
            rating = p.get("rating", "-")
            urc = p.get("userRatingCount", 0)
            s = p.get("_score", 0.0)

            # 기본 정보
            lines.append(f"### {idx}. {name}")
            lines.append(f"⭐ **{rating}** (리뷰 {urc}개) · 매칭 점수: **{s}**/1.0")
            lines.append(f"📍 {addr}\n")

            # 리뷰 기반 추천 이유 생성
            reason = generate_recommendation_reason(
                p, state.query, user_prefs, llm, use_llm=True
            )
            if reason:
                lines.append(f"💡 {reason}\n")

            # 장소 타입 정보
            types = p.get("types", [])
            if types:
                type_str = ", ".join(types[:3])  # 상위 3개만
                lines.append(f"🏷️ **키워드**: _{type_str}_\n")

            lines.append("---\n")  # 구분선
    else:
        lines.append("검색 결과가 충분하지 않습니다.")

    if state.rag_context:
        lines.append("\n📚 **메뉴/리뷰 컨텍스트**:")
        lines.append(state.rag_context)

    if state.confidence < 0.4:
        lines.append("\n⚠️ 어떤 취향인지 알려주면 더 좋은 결과를 알려줄게요_")

    state.answer = "\n".join(lines)
    return state


# ────────────────────────────────────────────────────────────────
# Streamlit UI (Chat + Map-ish)
# ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="LangGraph Places Explorer", layout="wide")
st.title("📍 LangGraph Places Explorer")

with st.sidebar:
    st.header("API status")
    if API_KEY:
        st.success("✅ Google Places API key set")
    else:
        st.warning("⚠️ API key not set")
        st.caption(
            "Google Places 검색을 사용하려면 .env 파일에 GOOGLE_MAPS_API_KEY를 설정하세요."
        )

    if TAVILY_API_KEY:
        st.success("✅ TAVILY API key set")
    else:
        st.info("ℹ️ TAVILY API key not set")
        st.caption(
            "검색 결과가 부족할 때 TAVILY를 사용하려면 .env 파일에 TAVILY_API_KEY를 설정하세요."
        )

# 기본 검색 설정값
DEFAULT_LAT = 37.4979
DEFAULT_LNG = 127.0276
DEFAULT_RADIUS = 1500
DEFAULT_PLACE_TYPE = "모든 장소"

# Memory: chat history in session
if "chat" not in st.session_state:
    st.session_state.chat = []  # list of {role, content}

if "last_places" not in st.session_state:
    st.session_state.last_places = []  # 이전 추천 장소 저장

#  전체 추천 이력 관리
if "recommendation_history" not in st.session_state:
    st.session_state.recommendation_history = []  # [{timestamp, query, places}]

user_msg = st.chat_input("예) 강남역 주변 카페 추천해줘")
if user_msg:
    st.session_state.chat.append({"role": "user", "content": user_msg})

# Show history
for turn in st.session_state.chat:
    with st.chat_message(turn["role"]):
        st.write(turn["content"])

# Run agent when latest user message exists
if st.session_state.chat and st.session_state.chat[-1]["role"] == "user":
    q = st.session_state.chat[-1]["content"]

    # Build retriever (if any index exists) - 캐싱 버전 사용
    retriever = get_retriever_cached("menus_reviews")

    # Create initial state
    state = AgentState(
        query=q,
        lat=DEFAULT_LAT,
        lng=DEFAULT_LNG,
        radius_m=DEFAULT_RADIUS,
        place_type=DEFAULT_PLACE_TYPE,
        requested_count=5,
        places=[],
        rag_context="",
        answer="",
        confidence=0.0,
    )

    # If LangGraph installed → use StateGraph; else sequential fall-back
    rag_on = True if chromadb else False

    if StateGraph is not None:
        graph = StateGraph(AgentState)
        graph.add_node("intent", node_intent)
        graph.add_node("geo_search", node_geo_search)
        graph.add_node("rerank", node_rerank)

        if rag_on:
            graph.add_node("retrieve_rag", lambda s: node_retrieve_rag(s, retriever))

        # Sequential Graph 노드 추가
        if NEO4J_URI:
            graph.add_node("sequential_enhance", node_sequential_enhance)

        graph.add_node("answer", node_answer)

        # Edges
        graph.set_entry_point("intent")
        graph.add_edge("intent", "geo_search")
        graph.add_edge("geo_search", "rerank")

        if rag_on:
            graph.add_edge("rerank", "retrieve_rag")
            if NEO4J_URI:
                graph.add_edge("retrieve_rag", "sequential_enhance")
                graph.add_edge("sequential_enhance", "answer")
            else:
                graph.add_edge("retrieve_rag", "answer")
        else:
            if NEO4J_URI:
                graph.add_edge("rerank", "sequential_enhance")
                graph.add_edge("sequential_enhance", "answer")
            else:
                graph.add_edge("rerank", "answer")

        app = graph.compile()
        out_state = app.invoke(state)
        if isinstance(out_state, dict):
            out_state = AgentState(**out_state)
    else:
        # Fallback sequential policy
        out_state = node_intent(state)

        if rag_on:
            out_state = node_retrieve_rag(out_state, retriever)
        out_state = node_answer(out_state)

    with st.chat_message("assistant"):
        st.write(out_state.answer)

    # AI 응답을 세션에 저장 (대화 이력 유지)
    st.session_state.chat.append({"role": "assistant", "content": out_state.answer})

    # Human-in-the-Loop: 맥락 기반 동적 제안
    confidence = (
        out_state["confidence"] if isinstance(out_state, dict) else out_state.confidence
    )
    places = out_state["places"] if isinstance(out_state, dict) else out_state.places

    # 추천 이력 저장
    if places:
        st.session_state.recommendation_history.append(
            {"query": q, "places": places, "timestamp": time.time()}
        )
        st.session_state.last_places = places

    if confidence < 0.4:
        st.info("결과 신뢰도가 낮습니다. 아래 제안으로 검색 결과를 개선해보세요.")

        # 맥락 기반 제안 생성
        suggestions = []

        # 1. 결과 수에 따른 제안
        if not places or len(places) < 3:
            suggestions.append(("🔍 검색 범위 확대", f"{q} 반경 3km 이내"))
            suggestions.append(
                (
                    "📍 위치 변경",
                    f"{q.replace('강남역', '홍대').replace('역삼', '신촌')} 추천",
                )
            )

        # 2. 쿼리 키워드 분석 후 제안
        query_lower = q.lower()
        if "카페" in q or "cafe" in query_lower:
            if "조용한" not in q:
                suggestions.append(
                    ("🤫 조용한 곳", f"{q} 조용하고 좌석 넓은 곳 위주로")
                )
            if "콘센트" not in q and "작업" not in q:
                suggestions.append(
                    ("💻 작업하기 좋은", f"{q} 콘센트 많고 와이파이 빠른 곳")
                )
            if "디저트" not in q and "케이크" not in q:
                suggestions.append(("🍰 디저트 맛집", f"{q} 디저트 맛있는 곳"))

        # 4. 기본 제안 (위 조건에 안 맞을 때)
        if len(suggestions) < 3:
            suggestions.append(("⭐ 평점 높은 곳", f"{q} 평점 4.5 이상"))
            suggestions.append(("💰 가성비", f"{q} 가격 저렴한 곳"))
            suggestions.append(("🆕 최근 오픈", f"{q} 신규 오픈한 곳"))

        # 상위 3개 제안만 표시
        suggestions = suggestions[:3]
        cols = st.columns(len(suggestions))

        for i, (label, refined_query) in enumerate(suggestions):
            if cols[i].button(label, key=f"suggest_{i}"):
                st.session_state.chat.append({"role": "user", "content": refined_query})
                st.rerun()
