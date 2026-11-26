from types import SimpleNamespace

import httpx
import openai
import pytest

from scenario_checker.challenge_recovery import BoundedConfig
from scenario_checker.schema import read_json


def fake_config(create):
    return SimpleNamespace(api_key="secret", base_url="https://api.openai.com/v1",
                           client=lambda: SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None))


def test_recovery_cap_prevents_extra_network_requests(tmp_path):
    sent = []
    def create(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(id="response_1")
    config = BoundedConfig(fake_config(create), tmp_path / "ledger.json", 1)
    client = config.client()
    client.responses.create(model="test")
    with pytest.raises(RuntimeError, match="no request sent"):
        client.responses.create(model="test")
    assert len(sent) == 1
    assert len(read_json(tmp_path / "ledger.json")["requests"]) == 1


def test_recovery_stops_after_connection_error(tmp_path):
    def fail(**kwargs):
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
    config = BoundedConfig(fake_config(fail), tmp_path / "ledger.json", 25)
    with pytest.raises(openai.APIConnectionError):
        config.client().responses.create(model="test")
    with pytest.raises(RuntimeError, match="stopped"):
        config.client().responses.create(model="test")
    assert len(read_json(tmp_path / "ledger.json")["requests"]) == 1
