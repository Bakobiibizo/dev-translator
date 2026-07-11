from fastapi.testclient import TestClient

from seamless_api.main import create_app


class FakeEngine:
    _loaded = True
    device = "cpu"

    def load(self):
        self._loaded = True

    def process(self, input_data, task, source_lang, target_lang):
        return f"{target_lang}:{input_data}"


def client():
    return TestClient(create_app(FakeEngine(), preload=False))


def test_health_and_readiness():
    with client() as api:
        assert api.get("/health").json() == {"status": "ok"}
        assert api.get("/ready").json()["status"] == "ready"


def test_simple_translation_contract():
    with client() as api:
        response = api.post(
            "/translate", json={"text": "hello", "source_lang": "eng", "target_lang": "spa"}
        )
        assert response.status_code == 200
        assert response.json() == {"text": "spa:hello"}


def test_legacy_frontend_contract():
    payload = {
        "data": {
            "input": "hello",
            "task_string": "text2text",
            "source_language": "eng",
            "target_language": "fra",
        }
    }
    with client() as api:
        assert (
            api.post("/modules/translation/process", json=payload).text == "[CString('fra:hello')]"
        )


def test_jobs_complete():
    payload = {
        "data": {
            "input": "hello",
            "task_string": "text2text",
            "source_language": "eng",
            "target_language": "deu",
        }
    }
    with client() as api:
        created = api.post("/jobs", json=payload).json()
        job = api.get(f"/jobs/{created['id']}").json()
        assert job["status"] == "completed"
        assert job["result"]["output"] == "deu:hello"


def test_rejects_empty_text():
    with client() as api:
        assert api.post("/translate", json={"text": ""}).status_code == 422
