"""API окна: очередь, история, пересчёт, имена, экспорт, звук, защита. Модели подменены (conftest)."""

import json
import subprocess
import time
from pathlib import Path

import pytest
from conftest import write_wav
from fastapi.testclient import TestClient

import gigaamx.server as server
from gigaamx.history import History
from gigaamx.jobs import render, utterance_parts, window_problems
from gigaamx.pipeline import wav_path

HDR = {"X-Gigaamx": "1"}


@pytest.fixture
def dirs(tmp_path):
    d = {k: tmp_path / k for k in ("history", "models", "cache", "exports")}
    d["models"].mkdir()
    return d


@pytest.fixture
def client(fake_models, dirs):
    app = server.create_app(
        history_dir=dirs["history"],
        models_dir=dirs["models"],
        cache_dir=dirs["cache"],
        export_dir=dirs["exports"],
        allowed_hosts={"testserver"},
    )
    with TestClient(app) as c:
        yield c


def wait_done(client, job_id, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.02)
    raise AssertionError("задача не завершилась")


def open_file(client, path):
    res = client.post("/api/jobs", json={"paths": [str(path)]}, headers=HDR)
    assert res.status_code == 200, res.text
    return wait_done(client, res.json()[0]["id"])


def test_job_runs_through_pipeline_and_lands_in_history(client, fake_models):
    src, _ = fake_models
    job = open_file(client, src)
    assert job["status"] == "done"
    assert job["title"] == "встреча"
    assert job["speakers"] == 2
    t = job["transcript"]
    assert [u["speaker"] for u in t["utterances"]] == ["Спикер 1", "Спикер 2"]
    (part,) = t["utterances"][0]["parts"]
    assert " ".join(w[0] for w in part["w"]) == "Мы закончили отчёт и сегодня отправим его клиенту."
    assert all(len(w) == 4 for w in part["w"])  # текст, начало, конец, уверенность в говорящем
    assert [s["label"] for s in t["speakers"]] == ["Спикер 1", "Спикер 2"]
    assert sum(s["share"] for s in t["speakers"]) == pytest.approx(1, abs=0.01)
    assert t["report"]["merges"][0]["target"] == "Спикер 1"  # фантом слит
    listed = client.get("/api/jobs").json()
    assert [j["id"] for j in listed] == [job["id"]]


def test_edits_move_words_and_tune_drops_them(client, fake_models):
    src, _ = fake_models
    job = open_file(client, src)
    labels = job["transcript"]["report"]["labels"]
    raw2 = labels["Спикер 2"]
    # «и сегодня» (1,5–2,4 с) — Спикеру 2
    res = client.put(
        f"/api/jobs/{job['id']}/edits",
        json={"edits": [{"op": "move", "start": 1.5, "end": 2.4, "to": raw2}]},
        headers=HDR,
    )
    assert res.status_code == 200, res.text
    view = res.json()
    assert view["settings"]["edits"] == [{"op": "move", "start": 1.5, "end": 2.4, "to": raw2}]
    assert view["transcript"]["report"]["words_edited"] == 2
    assert [u["speaker"] for u in view["transcript"]["utterances"]] == ["Спикер 1", "Спикер 2", "Спикер 1", "Спикер 2"]
    exported = client.post(f"/api/jobs/{job['id']}/export", json={"format": "json"}, headers=HDR).json()
    data = json.loads(Path(exported["path"]).read_text(encoding="utf-8"))
    assert data["labeling"] == "manual-corrected"
    assert len(data["edits"]) == 1
    rttm = client.post(f"/api/jobs/{job['id']}/export", json={"format": "rttm"}, headers=HDR).json()
    lines = Path(rttm["path"]).read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("SPEAKER встреча 1 0.000 ")
    assert lines[0].split()[7] == "Спикер_1"
    # другое число говорящих — другая разметка: правки сбрасываются
    res = client.post(f"/api/jobs/{job['id']}/tune", json={**job["settings"], "num_speakers": 3}, headers=HDR)
    assert res.json()["edits_dropped"] == 1
    assert res.json()["settings"]["edits"] == []


def test_bad_edit_is_rejected(client, fake_models):
    src, _ = fake_models
    job = open_file(client, src)
    res = client.put(f"/api/jobs/{job['id']}/edits", json={"edits": [{"op": "split"}]}, headers=HDR)
    assert res.status_code == 422


def test_voices_opt_in_save_and_forget(client, fake_models):
    src, _ = fake_models
    job = open_file(client, src)
    assert client.get("/api/voices").json() == {"enabled": False, "profiles": []}
    body = {"speaker": "Спикер 1", "name": "Анна"}
    assert client.post(f"/api/jobs/{job['id']}/voices", json=body, headers=HDR).status_code == 409  # без согласия
    assert client.put("/api/voices", json={"enabled": True}, headers=HDR).json()["enabled"] is True
    saved = client.post(f"/api/jobs/{job['id']}/voices", json=body, headers=HDR).json()
    assert [p["name"] for p in saved["profiles"]] == ["Анна"]
    assert "embedding" not in saved["profiles"][0]
    view = client.post(f"/api/jobs/{job['id']}/voices/match", headers=HDR).json()
    assert [(m["speaker"], m["name"]) for m in view["transcript"]["report"]["voice_matches"]] == [("Спикер 1", "Анна")]
    assert client.delete("/api/voices", headers=HDR).json()["profiles"] == []


def test_report_carries_name_suggestions(client, fake_models):
    src, _ = fake_models
    job = open_file(client, src)
    assert job["transcript"]["report"]["name_suggestions"] == []  # в тестовом диалоге имён нет


def test_same_file_opens_existing_job(client, fake_models):
    src, calls = fake_models
    first = open_file(client, src)
    again = client.post("/api/jobs", json={"paths": [str(src)]}, headers=HDR).json()
    assert again[0]["id"] == first["id"]
    assert calls["features"] == 1


def test_tune_recomputes_from_cache_even_without_source(client, fake_models):
    src, calls = fake_models
    job = open_file(client, src)
    src.unlink()  # исходник переместили: пересчёт идёт по ключу кэша
    res = client.post(
        f"/api/jobs/{job['id']}/tune",
        json={"preset": "meeting", "num_speakers": 3, "stereo_split": False, "backchannels": "drop"},
        headers=HDR,
    )
    assert res.status_code == 200, res.text
    view = res.json()
    assert view["settings"]["num_speakers"] == 3
    assert view["settings"]["preset"] == "meeting"
    assert view["transcript"]["report"]["merges"] == []  # число задано — фантомы не сливаются
    assert view["tuned_in"] >= 0
    assert (calls["features"], calls["asr"]) == (1, 1)
    assert view["source_exists"] is False


def test_tune_needs_finished_job_and_valid_settings(client, fake_models):
    src, _ = fake_models
    job = open_file(client, src)
    bad = client.post(f"/api/jobs/{job['id']}/tune", json={"num_speakers": 0}, headers=HDR)
    assert bad.status_code == 422
    assert client.post("/api/jobs/нет/tune", json={}, headers=HDR).status_code == 404


def test_names_apply_to_view_and_every_export_format(client, fake_models, dirs):
    src, _ = fake_models
    job = open_file(client, src)
    res = client.put(
        f"/api/jobs/{job['id']}/names", json={"names": {"Спикер 1": " Анна ", "Спикер 2": ""}}, headers=HDR
    )
    assert res.json() == {"names": {"Спикер 1": "Анна"}}
    paths = {}
    for fmt in ("txt", "md", "srt", "json"):
        out = client.post(f"/api/jobs/{job['id']}/export", json={"format": fmt}, headers=HDR).json()
        paths[fmt] = out["path"]
    assert all(p.startswith(str(dirs["exports"])) for p in paths.values())
    md = Path(paths["md"]).read_text(encoding="utf-8")
    assert md.startswith("# встреча")
    assert "**Анна**" in md
    assert "**Спикер 2**" in md
    assert "Анна: Мы закончили" in Path(paths["txt"]).read_text(encoding="utf-8")
    assert "Анна: Мы закончили" in Path(paths["srt"]).read_text(encoding="utf-8")
    data = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert data["speakers"] == ["Анна", "Спикер 2"]
    assert data["report"]["merges"][0]["target"] == "Анна"
    assert "speaker_stats" not in data
    assert "cache_key" not in data
    again = client.post(f"/api/jobs/{job['id']}/export", json={"format": "md"}, headers=HDR).json()
    assert again["path"].endswith("встреча.speakers 2.md")  # не перезаписывает прошлый экспорт


def test_upload_then_delete_removes_copy_and_cache(client, dirs, tmp_path):
    data = write_wav(tmp_path / "звонок.wav", seconds=10, seed=1).read_bytes()
    res = client.post("/api/upload", params={"name": "../звонок.wav"}, content=data, headers=HDR)
    assert res.status_code == 200, res.text
    job = wait_done(client, res.json()["id"])
    assert job["status"] == "done"
    assert job["title"] == "звонок"
    uploads = list((dirs["history"] / "uploads").iterdir())
    assert len(uploads) == 1
    assert (uploads[0] / "звонок.wav").is_file()
    key = History(dirs["history"]).get(job["id"]).cache_key
    assert (dirs["cache"] / key).is_dir()
    assert client.delete(f"/api/jobs/{job['id']}", headers=HDR).json() == {"ok": True}
    assert not uploads[0].exists()
    assert not (dirs["cache"] / key).exists()
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404


def test_failed_job_reports_error_and_can_retry(client, tmp_path):
    broken = tmp_path / "битый.m4a"
    broken.write_bytes(b"not audio at all")
    job = open_file(client, broken)
    assert job["status"] == "error"
    assert job["error"]
    write_wav(broken)  # пользователь заменил файл
    res = client.post(f"/api/jobs/{job['id']}/retry", headers=HDR)
    assert res.json()["status"] == "queued"
    assert wait_done(client, job["id"])["status"] == "done"


def test_audio_prefers_playable_source_then_cached_wav(client, fake_models, dirs):
    src, _ = fake_models
    job = open_file(client, src)
    res = client.get(f"/api/jobs/{job['id']}/audio", headers={"Range": "bytes=0-99"})
    assert res.status_code == 206
    assert res.headers["content-type"] == "audio/wav"
    assert len(res.content) == 100
    key = History(dirs["history"]).get(job["id"]).cache_key
    src.unlink()
    res = client.get(f"/api/jobs/{job['id']}/audio")
    assert res.status_code == 200
    assert res.content == wav_path(dirs["cache"], key).read_bytes()
    wav_path(dirs["cache"], key).unlink()
    assert client.get(f"/api/jobs/{job['id']}/audio").status_code == 404


def test_copy_sends_utf8_to_pbcopy_and_reveal_only_own_exports(client, fake_models, monkeypatch):
    src, _ = fake_models
    job = open_file(client, src)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: calls.append((args, kw)))
    client.post(f"/api/jobs/{job['id']}/copy", json={"format": "txt"}, headers=HDR)
    args, kw = calls[0]
    assert args == ["pbcopy"]
    assert kw["input"].decode("utf-8").startswith("[00:00:00] Спикер 1: Мы закончили")
    assert kw["env"]["LANG"] == "en_US.UTF-8"
    assert client.post("/api/reveal", json={"path": "/etc/passwd"}, headers=HDR).status_code == 404
    assert len(calls) == 1


def test_guard_rejects_foreign_host_and_requests_without_header(client, fake_models):
    src, _ = fake_models
    assert client.post("/api/jobs", json={"paths": [str(src)]}).status_code == 403
    assert client.get("/api/jobs", headers={"host": "evil.example:80"}).status_code == 403
    assert client.get("/api/jobs").status_code == 200


def test_static_page_and_env(client, dirs):
    assert "gigaamx" in client.get("/").text
    assert "app.js" in client.get("/").text
    env = client.get("/api/env").json()
    assert env["ready"] is False
    assert env["models_dir"] == str(dirs["models"])
    assert "https://huggingface.co/pyannote/segmentation-3.0" in env["gated"]
    assert env["download_mb"] > 900


def test_unfinished_jobs_are_marked_interrupted_on_start(dirs, fake_models):
    history = History(dirs["history"])
    stuck = history.add("старая", dirs["history"] / "нет.wav")
    history.update(stuck.id, status="running")
    history.close()
    app = server.create_app(history_dir=dirs["history"], models_dir=dirs["models"], cache_dir=dirs["cache"])
    with TestClient(app) as c:
        job = c.get(f"/api/jobs/{stuck.id}").json()
    assert job["status"] == "error"
    assert "прервана" in job["error"]


# ---------- чистые функции ----------


def test_utterance_parts_keep_asides_in_time_order_and_drop_trailing_dash():
    u = {
        "words": [
            {"text": "Значит,", "start": 0.0, "end": 0.4},
            {"text": "договорились.", "start": 2.0, "end": 2.6},
            {"text": "—", "start": 2.7, "end": 2.8},
        ],
        "asides": [{"speaker": "Спикер 2", "text": "угу", "start": 1.0, "end": 1.2}],
    }
    assert utterance_parts(u) == [
        {"w": [["Значит,", 0.0, 0.4, None]]},
        {"aside": "Спикер 2", "t": "угу", "s": 1.0, "e": 1.2},
        {"w": [["договорились.", 2.0, 2.6, None]]},
    ]


def test_render_json_renames_asides_and_history_roundtrip(tmp_path):
    history = History(tmp_path)
    job = history.add("встреча", tmp_path / "a.wav", settings={"num_speakers": 2})
    result = {
        "speakers": ["Спикер 1", "Спикер 2"],
        "utterances": [
            {
                "speaker": "Спикер 1",
                "start": 0,
                "end": 2,
                "text": "Да",
                "words": [{"text": "Да", "start": 0, "end": 1}],
                "asides": [{"speaker": "Спикер 2", "text": "угу", "start": 1, "end": 1.2}],
            }
        ],
        "report": {"merges": []},
        "speaker_stats": [],
        "cache_key": "k",
    }
    history.update(job.id, status="done", result=result, names={"Спикер 2": "Вера"}, cache_key="k")
    stored = history.get(job.id)
    assert stored.settings == {"preset": "auto", "num_speakers": 2, "stereo_split": False, "backchannels": "compact"}
    assert history.uses_cache_key("k")
    data = json.loads(render(stored, "json"))
    assert data["utterances"][0]["asides"][0]["speaker"] == "Вера"
    assert render(stored, "txt").strip() == "[00:00:00] Спикер 1: Да (Вера: угу)"
    assert [j.result for j in history.list()] == [None]  # список не тянет тяжёлые результаты


def test_window_problems_explain_access_in_one_line(monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
    gated = [
        "pyannote/speaker-diarization-3.1: закрытая модель. Примите условия: …",
        "pyannote/segmentation-3.0: закрытая модель. Примите условия: …",
        "Затем нужен токен Hugging Face.\n  …",
        "aystream/GigaAM-VAD-mlx: не удалось скачать (ConnectError: …). Проверьте сеть.",
    ]
    out = window_problems(gated, "v3_rnnt", has_token=False)
    assert out[0].startswith("Нужен доступ к pyannote")
    assert out[1].startswith("aystream/GigaAM-VAD-mlx")
    assert len(out) == 2
    rejected = window_problems(["pyannote/segmentation-3.0: токен не принят (истёк)"], "v3_rnnt", has_token=True)
    assert rejected == ["Hugging Face не принял токен: скопируйте его целиком, нужен тип Read."]
    terms = window_problems(["pyannote/segmentation-3.0: доступ закрыт."], "v3_rnnt", has_token=True)
    assert terms[0].startswith("Hugging Face не дал доступ")
