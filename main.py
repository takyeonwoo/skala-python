"""SKALA Day 1 종합 실습 (수집 · 검증 · 품질 파이프라인)
공개 API 3개를 비동기로 동시 수집한다.

실행: python main.py
"""

import asyncio
import time
from typing import Any

import httpx

# 서울(37.5665, 126.9780) 3일치 시간대별 기온·강수확률
WEATHER_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=37.5665&longitude=126.9780"
    "&hourly=temperature_2m,precipitation_probability"
    "&forecast_days=3&timezone=Asia/Seoul"
)
# 한국(alpha-3 코드 KOR) 국가 정보
COUNTRY_URL = "https://countries.dev/alpha/KOR"
# Google Public DNS(8.8.8.8)의 지역 정보
IP_URL = "http://ip-api.com/json/8.8.8.8"

# 키는 결과 딕셔너리의 키이자 저장 파일명의 접두어로 쓰인다.
API_ENDPOINTS = {
    "weather": WEATHER_URL,
    "country": COUNTRY_URL,
    "ip": IP_URL,
}

# 응답이 지연될 때 계속 기다리지 않도록 제한한다(초).
REQUEST_TIMEOUT = 10.0


class CollectionError(Exception):
    """수집 실패. httpx의 여러 오류를 하나의 타입으로 감싼다."""


async def fetch_json(client: httpx.AsyncClient, name: str, url: str) -> dict[str, Any]:
    """API 하나를 호출해 JSON을 반환한다.

    client는 요청마다 새로 만들면 커넥션 풀을 못 쓰기에 재사용한다.
    """
    try:
        response = await client.get(url)
        # 상태 코드 미확인 시 오류 페이지를 정상 데이터로 오인
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        raise CollectionError(f"[{name}] HTTP {exc.response.status_code} - {url}")
    except httpx.RequestError as exc:
        # 타임아웃, DNS 실패, 연결 거부처럼 응답 자체를 못받은 경우
        raise CollectionError(f"[{name}] 요청 실패: {exc} - {url}")
    except ValueError:
        raise CollectionError(f"[{name}] JSON 파싱 실패 - {url}")


async def collect_all() -> dict[str, dict[str, Any]]:
    """3개 API를 asyncio.gather()로 동시에 수집한다.

    HTTP 요청 대기는 CPU가 노는 시간이라, 순차로 부르면 요청 시간이 그대로 더해진다.
    gather로 묶으면 요청이 겹쳐 진행되어 가장 느린 요청 하나의 시간에 수렴한다.
    return_exceptions=True를 주면 한 API가 실패해도 나머지 결과를 살릴 수 있다.
    """
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        # coroutine은 만들어 둔 시점에는 아직 실행되지 않고, gather를 await할 때 같이 시작된다.
        tasks = [fetch_json(client, name, url) for name, url in API_ENDPOINTS.items()]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    collected = {}
    # gather는 넘긴 순서 그대로 결과를 돌려주므로 API 이름과 짝지을 수 있다.
    for name, result in zip(API_ENDPOINTS, results):
        if isinstance(result, Exception):
            print(f"  [수집 실패] {name}: {result}")
            continue
        print(f"  [수집 성공] {name}: 최상위 키 {len(result)}개")
        collected[name] = result

    return collected


async def measure_sequential_vs_concurrent() -> tuple[float, float]:
    """순차 수집과 동시 수집의 소요 시간(초)을 각각 잰다."""
    start = time.perf_counter()
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        for name, url in API_ENDPOINTS.items():
            # await를 하나씩 기다리므로 요청 시간이 그대로 더해진다.
            await fetch_json(client, name, url)
    sequential = time.perf_counter() - start

    start = time.perf_counter()
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        tasks = [fetch_json(client, name, url) for name, url in API_ENDPOINTS.items()]
        await asyncio.gather(*tasks)
    concurrent = time.perf_counter() - start

    return sequential, concurrent


def print_step(number: int, title: str) -> None:
    print(f"\n{'=' * 78}")
    print(f"[{number}단계] {title}")
    print("=" * 78)


async def run_pipeline() -> None:
    print_step(1, "비동기 수집 (asyncio.gather)")
    collected = await collect_all()
    if not collected:
        print("\n수집된 데이터가 없어 중단합니다.")
        return

    sequential, concurrent = await measure_sequential_vs_concurrent()
    print(f"\n  순차 수집: {sequential:.3f}초")
    print(f"  동시 수집: {concurrent:.3f}초")
    print(f"  속도 향상: {sequential / concurrent:.2f}배")

    print(f"\n{'=' * 78}")
    print("파이프라인 완료")
    print("=" * 78)


if __name__ == "__main__":
    asyncio.run(run_pipeline())
