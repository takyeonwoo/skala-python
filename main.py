"""SKALA Day 1 종합 실습 (수집 · 검증 · 품질 파이프라인)
공개 API 3개를 비동기로 동시 수집하고, Pydantic v2로 스키마를 검증한 뒤,
CSV와 Parquet 두 형식으로 저장해 성능을 비교한다.

실행: python main.py
"""

import asyncio
import time
import timeit
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import httpx
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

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

DATA_DIR = Path(__file__).resolve().parent / "data"

# 성능 측정 반복 횟수로, 한 번만 재면 값이 크게 흔들려서 여러 번 재고 평균을 낸다.
BENCH_NUMBER = 7


class CollectionError(Exception):
    """수집 실패. httpx의 여러 오류를 하나의 타입으로 감싼다."""


class WeatherHourly(BaseModel):
    """서울의 특정 시각 기온·강수확률 한 건."""

    # 문자열을 datetime으로 변환한다.
    time: datetime
    # 지구에서 관측 가능한 범위를 벗어나면 센서나 파싱 오류로 본다.
    temperature_2m: float = Field(ge=-60.0, le=60.0)
    # 확률이므로 0~100을 벗어날 수 없다.
    precipitation_probability: int = Field(ge=0, le=100)


class CountryInfo(BaseModel):
    """한국(KOR)의 국가 기본 정보."""

    name: str
    capital: str
    region: str
    population: int = Field(ge=0)
    area: float = Field(gt=0)
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    currency_code: str = Field(min_length=3, max_length=3)
    language: str


class IpInfo(BaseModel):
    """조회한 IP의 지리 정보."""

    query: str
    status: str
    country: str
    city: str
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    timezone: str
    isp: str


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


def parse_weather(raw: dict[str, Any]) -> list[WeatherHourly]:
    """Open-Meteo 응답을 시간대별 레코드 리스트로 바꾼다.

    원본은 필드별 배열이 따로 오는 구조이기에 표로 저장하려면 행 단위로 뒤집어야 한다.
    """
    hourly = raw["hourly"]
    times = hourly["time"]
    temperatures = hourly["temperature_2m"]
    probabilities = hourly["precipitation_probability"]

    # 길이가 다른 상태로 zip하면 파이썬이 짧은 쪽에 맞춰 조용히 잘라 버린다.
    # 오류도 안 나고 데이터도 남아서 가장 알아채기 어려운 오염이 되므로 먼저 확인한다.
    if not (len(times) == len(temperatures) == len(probabilities)):
        raise ValueError("hourly 배열들의 길이가 서로 다릅니다.")

    return [
        WeatherHourly(time=t, temperature_2m=temp, precipitation_probability=prob)
        for t, temp, prob in zip(times, temperatures, probabilities)
    ]


def parse_country(raw: dict[str, Any]) -> CountryInfo:
    """Countries.dev 응답에서 필요한 필드만 뽑아 검증한다.

    위경도와 통화, 언어가 배열 안에 들어 있어 표의 한 행으로 바로 옮길 수 없다.
    """
    latitude, longitude = raw["latlng"]
    currency_code = raw["currencies"][0]["code"]

    # 통화 코드는 ISO 4217 규격상 대문자다.
    if not currency_code.isupper():
        raise ValueError(f"통화 코드는 대문자여야 합니다: {currency_code}")

    return CountryInfo(
        name=raw["name"],
        capital=raw["capital"],
        region=raw["region"],
        population=raw["population"],
        area=raw["area"],
        latitude=latitude,
        longitude=longitude,
        currency_code=currency_code,
        language=raw["languages"][0]["name"],
    )


def parse_ip(raw: dict[str, Any]) -> IpInfo:
    """ip-api 응답에서 필요한 필드만 뽑아 검증한다."""
    # ip-api는 조회에 실패해도 HTTP 200을 준다. raise_for_status()만 믿으면
    # {"status": "fail"} 응답을 정상 데이터로 저장하게 되므로 본문을 직접 확인한다.
    if raw["status"] != "success":
        raise ValueError(f"ip-api 조회 실패: {raw['status']}")

    return IpInfo(
        query=raw["query"],
        status=raw["status"],
        country=raw["country"],
        city=raw["city"],
        lat=raw["lat"],
        lon=raw["lon"],
        timezone=raw["timezone"],
        isp=raw["isp"],
    )


def validate_all(collected: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """수집 결과 전체를 검증한다.

    API별로 try/except를 걸어 한 곳이 실패해도 나머지 검증은 계속한다.
    실패한 API는 반환값에서 빠지므로 저장 단계로 넘어가지 않는다.
    """
    parsers = {
        "weather": parse_weather,
        "country": parse_country,
        "ip": parse_ip,
    }

    validated: dict[str, Any] = {}
    for name, parse in parsers.items():
        if name not in collected:
            print(f"  [검증 건너뜀] {name}: 수집 단계에서 실패함")
            continue

        try:
            result = parse(collected[name])
        except ValidationError as exc:
            # 어떤 필드가 왜 실패했는지 남겨야 원인을 추적할 수 있다.
            print(f"  [검증 실패] {name}: {exc.error_count()}건의 오류")
            for error in exc.errors():
                location = ".".join(str(part) for part in error["loc"])
                print(f"      - {location}: {error['msg']}")
            continue
        except (KeyError, IndexError, ValueError) as exc:
            # 응답 구조가 예상과 다르거나 값이 규칙에 어긋난 경우
            print(f"  [구조 오류] {name}: {exc}")
            continue

        count = len(result) if isinstance(result, list) else 1
        print(f"  [검증 성공] {name}: {count}건 통과")
        validated[name] = result

    return validated


def to_dataframe(records: BaseModel | list[BaseModel]) -> pd.DataFrame:
    """검증된 모델을 DataFrame으로 바꾼다. 단일 모델은 1행짜리 표가 된다."""
    if isinstance(records, BaseModel):
        records = [records]
    return pd.DataFrame([record.model_dump() for record in records])


def measure(func: Callable[[], Any]) -> float:
    """실행 시간을 여러 번 반복 측정해 1회당 평균(초)을 반환한다.

    디스크 캐시나 OS 스케줄링 때문에 한 번만 재면 값이 크게 흔들린다.
    """
    return timeit.timeit(func, number=BENCH_NUMBER) / BENCH_NUMBER


def benchmark_formats(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """CSV/Parquet으로 저장하고 쓰기·읽기 시간과 파일 크기를 잰다."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / f"{name}.csv"
    parquet_path = DATA_DIR / f"{name}.parquet"

    # index=False: 의미 없는 행 번호가 열로 저장되는 것을 막는다.
    csv_write = measure(lambda: df.to_csv(csv_path, index=False))
    parquet_write = measure(lambda: df.to_parquet(parquet_path, index=False))
    csv_read = measure(lambda: pd.read_csv(csv_path))
    parquet_read = measure(lambda: pd.read_parquet(parquet_path))

    return {
        "dataset": name,
        "rows": len(df),
        "csv_write_ms": round(csv_write * 1000, 3),
        "pq_write_ms": round(parquet_write * 1000, 3),
        "csv_read_ms": round(csv_read * 1000, 3),
        "pq_read_ms": round(parquet_read * 1000, 3),
        "csv_KB": round(csv_path.stat().st_size / 1024, 1),
        "pq_KB": round(parquet_path.stat().st_size / 1024, 1),
    }


def print_dtype_comparison(df: pd.DataFrame, name: str) -> None:
    """저장 후 다시 읽었을 때 자료형이 보존되는지 비교한다.

    CSV는 값을 전부 텍스트로 적어서 타입 정보가 사라지고 읽을 때 pandas가 다시 추측한다.
    Parquet은 스키마를 파일 안에 같이 저장하므로 그대로 복원된다.
    """
    csv_back = pd.read_csv(DATA_DIR / f"{name}.csv")
    parquet_back = pd.read_parquet(DATA_DIR / f"{name}.parquet")

    comparison = pd.DataFrame(
        {"original": df.dtypes, "csv": csv_back.dtypes, "parquet": parquet_back.dtypes}
    ).astype(str)

    print(f"\n  [{name}] 저장 후 자료형 비교")
    print(comparison.to_string())


def save_and_compare(validated: dict[str, Any]) -> pd.DataFrame:
    """검증된 데이터를 저장하고 형식별 성능 측정 결과를 표로 돌려준다.

    실제 수집 데이터는 74행뿐이라 파일 열기 같은 고정 비용이 대부분을 차지해
    형식 간 차이가 드러나지 않는다. 따라서 날씨 데이터를 복제해 규모를 키운
    데이터셋도 같이 측정하여, 행 수가 늘 때 격차가 어떻게 벌어지는지 확인한다.
    """
    results = []
    frames = {}

    for name, records in validated.items():
        df = to_dataframe(records)
        frames[name] = df
        results.append(benchmark_formats(df, name))
        print(f"  [저장 완료] {name}: {len(df)}행 -> {name}.csv, {name}.parquet")

    if "weather" in frames:
        for multiplier in (100, 1000):
            scaled = pd.concat([frames["weather"]] * multiplier, ignore_index=True)
            results.append(benchmark_formats(scaled, f"weather_x{multiplier}"))
            print(f"  [저장 완료] weather_x{multiplier}: {len(scaled)}행 (규모 비교용)")

        print_dtype_comparison(frames["weather"], "weather")

    return pd.DataFrame(results)


BAD_SAMPLES = [
    (
        "타입 오류 (기온이 숫자가 아닌 문자열)",
        {
            "time": "2026-08-03T00:00",
            "temperature_2m": "매우 더움",
            "precipitation_probability": 10,
        },
    ),
    (
        "범위 초과 (기온 999도)",
        {"time": "2026-08-03T00:00", "temperature_2m": 999.0, "precipitation_probability": 10},
    ),
    (
        "범위 초과 (강수확률 150%)",
        {"time": "2026-08-03T00:00", "temperature_2m": 25.0, "precipitation_probability": 150},
    ),
    (
        "필수 필드 누락 (time 없음)",
        {"temperature_2m": 25.0, "precipitation_probability": 10},
    ),
]


def demo_validation_failure() -> None:
    """오염된 데이터를 넣어 검증이 막는지 확인한다.

    정상 데이터만 흘려보내면 검증 로직이 일을 하는지 알 수 없다.
    """
    for description, payload in BAD_SAMPLES:
        try:
            WeatherHourly.model_validate(payload)
        except ValidationError as exc:
            error = exc.errors()[0]
            location = ".".join(str(part) for part in error["loc"])
            print(f"  [차단 성공] {description}")
            print(f"      -> {location}: {error['msg']}")
        else:
            # 여기에 오면 검증 규칙에 구멍이 있다는 뜻이다.
            print(f"  [검증 누락] {description} 이(가) 통과해 버렸습니다.")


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

    print_step(2, "스키마 검증 (Pydantic v2)")
    validated = validate_all(collected)
    if not validated:
        print("\n검증을 통과한 데이터가 없어 저장을 건너뜁니다.")
        return

    print_step(3, "저장 및 CSV vs Parquet 성능 비교")
    results = save_and_compare(validated)
    print()
    print(results.to_string(index=False))
    print(f"\n  저장 위치: {DATA_DIR}")

    print_step(4, "검증 실패 시나리오 확인")
    demo_validation_failure()

    print(f"\n{'=' * 78}")
    print("파이프라인 완료")
    print("=" * 78)


if __name__ == "__main__":
    asyncio.run(run_pipeline())
