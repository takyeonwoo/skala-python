"""스키마 검증 테스트.

실제 API를 호출하면 날씨 값이 바뀌거나 네트워크가 끊겼을 때 테스트가 실패해서
코드 문제인지 환경 문제인지 구분할 수 없다. 그래서 고정 샘플로만 검증한다.
"""

import pytest
from pydantic import ValidationError

from main import (
    IpInfo,
    WeatherHourly,
    parse_country,
    parse_ip,
    parse_weather,
    to_dataframe,
    validate_all,
)

# 실제 API 응답 구조를 줄인 샘플
WEATHER_SAMPLE = {
    "hourly": {
        "time": ["2026-08-03T00:00", "2026-08-03T01:00"],
        "temperature_2m": [25.3, 24.9],
        "precipitation_probability": [0, 15],
    }
}

COUNTRY_SAMPLE = {
    "name": "Korea (Republic of)",
    "capital": "Seoul",
    "region": "Asia",
    "population": 51780579,
    "area": 100210,
    "latlng": [37, 127.5],
    "currencies": [{"code": "KRW", "name": "South Korean won", "symbol": "₩"}],
    "languages": [{"name": "Korean", "iso639_1": "ko"}],
}

IP_SAMPLE = {
    "status": "success",
    "country": "United States",
    "city": "Ashburn",
    "lat": 39.03,
    "lon": -77.5,
    "timezone": "America/New_York",
    "isp": "Google LLC",
    "query": "8.8.8.8",
}


class TestValidInput:
    def test_weather_parses_all_rows(self):
        """열 지향 응답이 행 지향 레코드로 정확히 뒤집혀야 한다."""
        rows = parse_weather(WEATHER_SAMPLE)

        assert len(rows) == 2
        assert rows[0].time.hour == 0
        assert rows[1].time.hour == 1
        # 값이 서로 밀리지 않고 같은 시각끼리 묶였는지 확인
        assert rows[0].temperature_2m == 25.3
        assert rows[1].precipitation_probability == 15

    def test_country_flattens_nested_fields(self):
        """배열 안에 있던 위경도, 통화, 언어가 평탄한 필드로 풀려야 한다."""
        country = parse_country(COUNTRY_SAMPLE)

        assert country.latitude == 37.0
        assert country.longitude == 127.5
        assert country.currency_code == "KRW"
        assert country.language == "Korean"

    def test_country_sample_is_not_mutated(self):
        """검증 함수가 넘겨받은 원본 딕셔너리를 고치면 안 된다."""
        parse_country(COUNTRY_SAMPLE)

        assert "latitude" not in COUNTRY_SAMPLE

    def test_ip_parses_successfully(self):
        ip_info = parse_ip(IP_SAMPLE)

        assert ip_info.query == "8.8.8.8"
        assert ip_info.city == "Ashburn"


class TestTypeValidation:
    def test_non_numeric_temperature_rejected(self):
        with pytest.raises(ValidationError) as exc_info:
            WeatherHourly(
                time="2026-08-03T00:00",
                temperature_2m="매우 더움",
                precipitation_probability=10,
            )

        assert exc_info.value.errors()[0]["loc"] == ("temperature_2m",)

    def test_invalid_datetime_rejected(self):
        with pytest.raises(ValidationError):
            WeatherHourly(time="어제", temperature_2m=25.0, precipitation_probability=10)

    def test_missing_required_field_rejected(self):
        with pytest.raises(ValidationError) as exc_info:
            WeatherHourly(temperature_2m=25.0, precipitation_probability=10)

        assert exc_info.value.errors()[0]["type"] == "missing"

    def test_numeric_string_is_coerced(self):
        """Pydantic v2는 안전하게 변환 가능한 문자열은 허용한다.

        어디까지 통과하는지 적어 두지 않으면 나중에 헷갈린다.
        """
        row = WeatherHourly(
            time="2026-08-03T00:00",
            temperature_2m="25.3",
            precipitation_probability=10,
        )

        assert row.temperature_2m == 25.3


class TestRangeValidation:
    @pytest.mark.parametrize("temperature", [999.0, -100.0])
    def test_out_of_range_temperature_rejected(self, temperature):
        with pytest.raises(ValidationError):
            WeatherHourly(
                time="2026-08-03T00:00",
                temperature_2m=temperature,
                precipitation_probability=10,
            )

    @pytest.mark.parametrize("probability", [150, -5])
    def test_out_of_range_probability_rejected(self, probability):
        with pytest.raises(ValidationError):
            WeatherHourly(
                time="2026-08-03T00:00",
                temperature_2m=25.0,
                precipitation_probability=probability,
            )

    def test_negative_population_rejected(self):
        with pytest.raises(ValidationError):
            parse_country({**COUNTRY_SAMPLE, "population": -1})

    def test_invalid_latitude_rejected(self):
        with pytest.raises(ValidationError):
            parse_country({**COUNTRY_SAMPLE, "latlng": [200, 127.5]})

    def test_lowercase_currency_code_rejected(self):
        """통화 코드는 ISO 4217 규격상 대문자여야 한다."""
        with pytest.raises(ValueError, match="대문자"):
            parse_country({**COUNTRY_SAMPLE, "currencies": [{"code": "krw"}]})

    def test_failed_ip_status_rejected(self):
        """ip-api는 실패해도 HTTP 200을 주므로 본문 status로 걸러야 한다."""
        with pytest.raises(ValueError, match="조회 실패"):
            parse_ip({**IP_SAMPLE, "status": "fail"})


class TestStructureAndIntegration:
    def test_mismatched_array_length_rejected(self):
        """배열 길이가 다르면 값이 밀려 붙으므로 오류를 내야 한다."""
        broken = {
            "hourly": {
                "time": ["2026-08-03T00:00", "2026-08-03T01:00"],
                "temperature_2m": [25.3],
                "precipitation_probability": [0, 15],
            }
        }

        with pytest.raises(ValueError):
            parse_weather(broken)

    def test_validate_all_isolates_failure(self):
        """한 API가 실패해도 나머지 결과는 살아남아야 한다."""
        collected = {
            "weather": WEATHER_SAMPLE,
            "country": {**COUNTRY_SAMPLE, "population": -1},
            "ip": IP_SAMPLE,
        }

        validated = validate_all(collected)

        assert "country" not in validated
        assert len(validated["weather"]) == 2
        assert isinstance(validated["ip"], IpInfo)

    def test_validate_all_skips_uncollected(self):
        validated = validate_all({"ip": IP_SAMPLE})

        assert set(validated) == {"ip"}

    def test_extra_fields_are_ignored(self):
        """API가 새 필드를 추가해도 파이프라인이 깨지지 않아야 한다."""
        ip_info = parse_ip({**IP_SAMPLE, "새로운_필드": "예상치 못한 값"})

        assert ip_info.query == "8.8.8.8"


def test_to_dataframe_shape():
    df = to_dataframe(parse_weather(WEATHER_SAMPLE))

    assert df.shape == (2, 3)
    assert list(df.columns) == ["time", "temperature_2m", "precipitation_probability"]


def test_to_dataframe_accepts_single_model():
    """단일 모델도 1행짜리 DataFrame이 되어야 한다."""
    df = to_dataframe(parse_country(COUNTRY_SAMPLE))

    assert len(df) == 1
    assert df.loc[0, "capital"] == "Seoul"
