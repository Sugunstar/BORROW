import time as real_time

import pytest

import borrow_serv


LIFECYCLE = ("prepare", "launch", "public_url", "stop", "alive")


def test_both_engines_expose_the_same_lifecycle():
    assert set(borrow_serv.ENGINES) == {"llamacpp", "strata"}
    for engine in borrow_serv.ENGINES.values():
        assert all(callable(getattr(engine, name)) for name in LIFECYCLE)
    # Engines own no models: every profile declares its own engine.
    assert all(profile.engine in borrow_serv.ENGINES for profile in borrow_serv.PROFILES.values())


def test_get_engine_validates_name():
    assert borrow_serv.get_engine("llamacpp").name == "llamacpp"
    assert borrow_serv.get_engine("STRATA").name == "strata"
    with pytest.raises(RuntimeError, match="Unknown inference engine"):
        borrow_serv.get_engine("vllm")
    with pytest.raises(RuntimeError, match="Unknown inference engine"):
        borrow_serv.get_engine("")


def test_profile_order_uses_selected_profile(monkeypatch):
    monkeypatch.setattr(borrow_serv, "PROFILE", "qwen-coder-14b")
    assert borrow_serv.profile_order(32)[0] == "qwen-coder-14b"
    monkeypatch.setattr(borrow_serv, "PROFILE", "missing")
    with pytest.raises(RuntimeError, match="Profile 'missing' not found"):
        borrow_serv.profile_order(32)


def test_drop_in_profiles_json(monkeypatch):
    monkeypatch.setenv("BORROW_PROFILES_JSON", '{"custom": {"engine": "strata", '
                       '"model": {"family": "inkling-2-mini", "model": "sq-20"}, '
                       '"ctx": 32768, "min_vram_gb": 24}}')
    profiles = borrow_serv.load_profiles()
    assert profiles["custom"].engine == "strata"
    assert profiles["custom"].model["model"] == "sq-20"
    assert "inkling-mini" in profiles
    monkeypatch.setenv("BORROW_PROFILES_JSON", "not json")
    with pytest.raises(RuntimeError, match="not valid JSON"):
        borrow_serv.load_profiles()


def test_drop_in_profiles_are_validated(monkeypatch):
    for bad, message in [
        ('{"x": {"engine": "vllm", "model": {}}}', "Unknown inference engine"),
        ('{"x": {"engine": "llamacpp", "model": {"repo": "r"}}}', "missing model keys: quant"),
        ('{"inkling-mini": {"engine": "strata", "model": {"family": "f", "model": "m"}}}',
         "would overwrite a built-in"),
        ('{"x": {"engine": "strata", "model": {"family": "f", "model": "m"}, "ctx": 0}}',
         "needs ctx > 0"),
    ]:
        monkeypatch.setenv("BORROW_PROFILES_JSON", bad)
        with pytest.raises(RuntimeError, match=message):
            borrow_serv.load_profiles()


def test_drop_in_profile_engine_args(monkeypatch):
    monkeypatch.setenv("BORROW_PROFILES_JSON", '{"x": {"engine": "llamacpp", '
                       '"model": {"repo": "r", "quant": "q"}, "engine_args": ["-b", "256"]}}')
    assert borrow_serv.load_profiles()["x"].engine_args == ("-b", "256")

    monkeypatch.setenv("BORROW_PROFILES_JSON", '{"x": {"engine": "llamacpp", '
                       '"model": {"repo": "r", "quant": "q"}, "engine_args": "-b"}}')
    with pytest.raises(RuntimeError, match="engine_args must be a list"):
        borrow_serv.load_profiles()


def test_strata_launch_command_comes_from_the_profile(monkeypatch, tmp_path):
    captured = {}

    class FakeProc:
        returncode = None

        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return FakeProc()

    def fake_wait(base, log, timeout=600, proc=object(), allow_clean_exit=False):
        captured.update(base=base, timeout=timeout, proc=proc, allow_clean_exit=allow_clean_exit)

    monkeypatch.setattr(borrow_serv, "WORK", str(tmp_path))
    monkeypatch.setattr(borrow_serv, "SERVER_PROC", None)
    monkeypatch.setattr(borrow_serv.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(borrow_serv, "wait_for_server", fake_wait)
    monkeypatch.setattr(borrow_serv, "stop_strata", lambda: None)

    profile = borrow_serv.PROFILES["inkling-mini-strata"]
    borrow_serv.launch_strata(profile, "/usr/bin/strata", "SECRET")

    assert captured["cmd"] == [
        "/usr/bin/strata", "launch", "--family", "inkling-2-mini", "--model", "sq-10",
        "--context", "32k", "--yes", "--no-tui", "--port", str(borrow_serv.PORT),
        "--access", "cloudflare", "--api-key", "SECRET",
    ]
    assert captured["base"] == f"http://127.0.0.1:{borrow_serv.PORT}"
    assert captured["timeout"] == 1800
    assert isinstance(captured["proc"], FakeProc)   # tracked, but a clean exit is allowed
    assert captured["allow_clean_exit"] is True
    assert captured["kwargs"]["env"]["STRATA_CLOUDFLARED"] == str(tmp_path / "cloudflared")
    assert captured["kwargs"]["start_new_session"] is True


def test_launch_llamacpp_passes_profile_engine_args(monkeypatch):
    captured = {}

    def fake_start(path, ctx, repo, extra_args=(), extra_env=None):
        captured.update(path=path, ctx=ctx, repo=repo,
                        extra_args=extra_args, extra_env=extra_env)

    monkeypatch.setattr(borrow_serv, "start_server", fake_start)
    profile = borrow_serv.Profile("llamacpp", {"repo": "r", "quant": "q"},
                                  204800, 24, "", ("-b", "512"), ("FOO=1",))
    borrow_serv.launch_llamacpp(profile, "/model.gguf", "KEY")

    assert captured == {"path": "/model.gguf", "ctx": 204800, "repo": "r",
                        "extra_args": ("-b", "512"), "extra_env": {"FOO": "1"}}


def test_strata_launch_appends_profile_engine_args(monkeypatch, tmp_path):
    captured = {}

    class FakeProc:
        returncode = None

        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        return FakeProc()

    monkeypatch.setattr(borrow_serv, "WORK", str(tmp_path))
    monkeypatch.setattr(borrow_serv, "SERVER_PROC", None)
    monkeypatch.setattr(borrow_serv.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(borrow_serv, "wait_for_server", lambda *a, **k: None)
    monkeypatch.setattr(borrow_serv, "stop_strata", lambda: None)

    profile = borrow_serv.PROFILES["inkling-mini-strata-200k"]
    borrow_serv.launch_strata(profile, "/usr/bin/strata", "KEY")

    assert "--context" in captured["cmd"] and "200k" in captured["cmd"]
    assert captured["cmd"][-4:] == ["--vision", "off", "--parallel", "1"]


def test_server_env_points_backend_at_binary_dir(monkeypatch, tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_text("")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing")

    env = borrow_serv.server_env(str(binary))

    assert env["GGML_BACKEND_PATH"] == str(tmp_path)
    assert str(tmp_path) in env["LD_LIBRARY_PATH"].split(":")
    assert "/existing" in env["LD_LIBRARY_PATH"].split(":")


def test_missing_shared_libs_parses_ldd(monkeypatch):
    class Result:
        stdout = "libcudart.so.12 => not found\nlibc.so.6 => /lib/libc.so.6\n"

    monkeypatch.setattr(borrow_serv.subprocess, "run", lambda *a, **k: Result())

    assert borrow_serv.missing_shared_libs("/x/libggml-cuda.so") == ["libcudart.so.12"]


def test_strata_sm75_profile_sets_kernel_env(monkeypatch, tmp_path):
    captured = {}

    class FakeProc:
        returncode = None

        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        return FakeProc()

    monkeypatch.setattr(borrow_serv, "WORK", str(tmp_path))
    monkeypatch.setattr(borrow_serv, "SERVER_PROC", None)
    monkeypatch.setattr(borrow_serv.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(borrow_serv, "wait_for_server", lambda *a, **k: None)
    monkeypatch.setattr(borrow_serv, "stop_strata", lambda: None)

    profile = borrow_serv.PROFILES["inkling-mini-strata-32k-sm75"]
    borrow_serv.launch_strata(profile, "/usr/bin/strata", "KEY")

    assert captured["env"]["STRATA_SM75_PERF"] == "1"
    assert "--split-engine" in captured["cmd"]


def test_drop_in_profile_engine_env(monkeypatch):
    monkeypatch.setenv("BORROW_PROFILES_JSON", '{"x": {"engine": "llamacpp", '
                       '"model": {"repo": "r", "quant": "q"}, "engine_env": ["FOO=1"]}}')
    assert borrow_serv.load_profiles()["x"].engine_env == ("FOO=1",)

    monkeypatch.setenv("BORROW_PROFILES_JSON", '{"x": {"engine": "llamacpp", '
                       '"model": {"repo": "r", "quant": "q"}, "engine_env": ["FOO"]}}')
    with pytest.raises(RuntimeError, match="KEY=VALUE"):
        borrow_serv.load_profiles()


def test_prepare_llamacpp_surfaces_model_download_error(monkeypatch):
    monkeypatch.setattr(borrow_serv, "MODEL_PREPARE_ERROR", None)
    monkeypatch.setattr(borrow_serv, "setup_llama_cpp", lambda arch, require_inkling=False: None)
    monkeypatch.setattr(borrow_serv, "_preinstall_download_deps", lambda: None)
    monkeypatch.setattr(borrow_serv, "download_model",
                        lambda repo, quant: (_ for _ in ()).throw(OSError("no net")))
    profile = borrow_serv.Profile("llamacpp", {"repo": "r", "quant": "q"}, 32768, 10)

    assert borrow_serv.prepare_llamacpp("75", 32, profile) is None
    assert isinstance(borrow_serv.MODEL_PREPARE_ERROR, OSError)


def test_wait_for_server_fails_fast_on_launcher_error(monkeypatch, tmp_path):
    class FailedProc:
        returncode = 1

        def poll(self):
            return 1

    log = tmp_path / "server.log"
    log.write_text("boom")
    monkeypatch.setattr(borrow_serv.requests, "get",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not poll health")))

    with pytest.raises(RuntimeError, match=r"exited early \(code 1\)"):
        borrow_serv.wait_for_server("http://x", str(log), timeout=5,
                                    proc=FailedProc(), allow_clean_exit=True)


def test_wait_for_server_allows_clean_launcher_exit(monkeypatch, tmp_path):
    class CleanProc:
        returncode = 0

        def poll(self):
            return 0

    log = tmp_path / "server.log"
    log.write_text("ok")
    monkeypatch.setattr(borrow_serv.requests, "get",
                        lambda *a, **k: type("R", (), {"status_code": 200})())

    borrow_serv.wait_for_server("http://x", str(log), timeout=1,
                                proc=CleanProc(), allow_clean_exit=True)


class FakeEngine:
    requires_cloudflared = False

    def __init__(self, name, prepare_error=None, launch_error=None, stop_error=None):
        self.name = name
        self.calls = []
        self.prepare_error = prepare_error
        self.launch_error = launch_error
        self.stop_error = stop_error

    def prepare(self, arch, vram, profile):
        self.calls.append(("prepare", profile))
        if self.prepare_error:
            raise self.prepare_error
        return "runtime"

    def launch(self, profile, prepared, api_key):
        self.calls.append(("launch", api_key))
        if self.launch_error:
            raise self.launch_error

    def public_url(self):
        self.calls.append("url")
        return "https://fake.trycloudflare.com"

    def alive(self):
        return True

    def stop(self):
        self.calls.append("stop")
        if self.stop_error:
            raise self.stop_error


class Clock:
    @staticmethod
    def time():
        return real_time.time()

    @staticmethod
    def sleep(_):
        raise KeyboardInterrupt


def _main_env(monkeypatch, tmp_path, profiles, engines, profile_name):
    monkeypatch.setattr(borrow_serv, "PROFILE", profile_name)
    monkeypatch.setattr(borrow_serv, "PROFILES", profiles)
    monkeypatch.setattr(borrow_serv, "get_engine", lambda name: engines[name])
    monkeypatch.setattr(borrow_serv, "check_internet", lambda: None)
    monkeypatch.setattr(borrow_serv, "check_gpus", lambda: ("75", 32))
    monkeypatch.setattr(borrow_serv, "pick_workdir", lambda: str(tmp_path))
    monkeypatch.setattr(borrow_serv, "_download_cloudflared", lambda: None)
    monkeypatch.setattr(borrow_serv, "test_chat", lambda base: None)
    monkeypatch.setattr(borrow_serv, "time", Clock)
    monkeypatch.setattr(borrow_serv, "SERVER_PROC", None)
    monkeypatch.setattr(borrow_serv, "SERVER_BIN", None)
    monkeypatch.setattr(borrow_serv, "TUNNEL_PROC", None)
    monkeypatch.setattr(borrow_serv, "ACTIVE_ENGINE", None)
    monkeypatch.setattr(borrow_serv, "WORK", None)
    monkeypatch.setattr(borrow_serv, "MODEL_PREPARE_ERROR", None)


def test_main_drives_any_engine_without_engine_specific_calls(monkeypatch, tmp_path):
    profile = borrow_serv.Profile("fake", {"anything": 1}, 32768, 10)
    engine = FakeEngine("fake")
    _main_env(monkeypatch, tmp_path, {"fake-profile": profile}, {"fake": engine}, "fake-profile")

    borrow_serv.main()

    assert engine.calls == [("prepare", profile), ("launch", borrow_serv.API_KEY), "url", "stop"]


def test_main_auto_falls_back_when_first_engine_cannot_prepare(monkeypatch, tmp_path):
    p1 = borrow_serv.Profile("broken", {"anything": 1}, 32768, 10)
    p2 = borrow_serv.Profile("good", {"anything": 2}, 32768, 10)
    broken, good = FakeEngine("broken", prepare_error=OSError("install failed")), FakeEngine("good")
    _main_env(monkeypatch, tmp_path, {"p1": p1, "p2": p2},
              {"broken": broken, "good": good}, "auto")

    borrow_serv.main()

    assert ("prepare", p1) in broken.calls
    assert ("launch", borrow_serv.API_KEY) in good.calls
    assert good.calls[-1] == "stop"


def test_main_auto_skips_none_prepare_without_launching_it(monkeypatch, tmp_path):
    class DownloadFailsEngine(FakeEngine):
        def prepare(self, arch, vram, profile):
            self.calls.append(("prepare", profile))
            borrow_serv.MODEL_PREPARE_ERROR = OSError("download failed")
            return None

    p1 = borrow_serv.Profile("broken", {"anything": 1}, 32768, 10)
    p2 = borrow_serv.Profile("good", {"anything": 2}, 32768, 10)
    broken, good = DownloadFailsEngine("broken"), FakeEngine("good")
    _main_env(monkeypatch, tmp_path, {"p1": p1, "p2": p2},
              {"broken": broken, "good": good}, "auto")

    borrow_serv.main()

    assert ("launch", borrow_serv.API_KEY) not in broken.calls
    assert ("launch", borrow_serv.API_KEY) in good.calls


def test_main_auto_raises_when_every_profile_fails(monkeypatch, tmp_path):
    profile = borrow_serv.Profile("broken", {"anything": 1}, 32768, 10)
    engine = FakeEngine("broken", prepare_error=OSError("install failed"))
    _main_env(monkeypatch, tmp_path, {"only": profile}, {"broken": engine}, "auto")
    monkeypatch.setattr(borrow_serv, "profile_order", lambda vram, profiles: ["only"])

    with pytest.raises(RuntimeError, match="All profiles failed"):
        borrow_serv.main()


def test_launch_failure_survives_a_failing_stop(monkeypatch, tmp_path):
    profile = borrow_serv.Profile("fake", {"anything": 1}, 32768, 10)
    engine = FakeEngine("fake", launch_error=RuntimeError("launch failed"),
                        stop_error=RuntimeError("stop failed"))
    _main_env(monkeypatch, tmp_path, {"fake-profile": profile}, {"fake": engine}, "fake-profile")

    with pytest.raises(RuntimeError, match="Selected profile fake-profile failed: launch failed"):
        borrow_serv.main()


def test_wait_for_server_fails_after_clean_exit_without_health(monkeypatch, tmp_path):
    class CleanProc:
        returncode = 0

        def poll(self):
            return 0

    log = tmp_path / "server.log"
    log.write_text("nothing was started")
    monkeypatch.setattr(borrow_serv.requests, "get",
                        lambda *a, **k: type("R", (), {"status_code": 503})())
    monkeypatch.setattr(borrow_serv.time, "sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="exited cleanly"):
        borrow_serv.wait_for_server("http://x", str(log), timeout=5,
                                    proc=CleanProc(), allow_clean_exit=True,
                                    clean_exit_grace=-1)


def test_wait_for_server_ignores_dead_launcher_when_opted_out(monkeypatch, tmp_path):
    class DeadProc:
        returncode = 0

        def poll(self):
            return 0

    log = tmp_path / "server.log"
    log.write_text("ready")
    monkeypatch.setattr(borrow_serv, "SERVER_PROC", DeadProc())
    monkeypatch.setattr(borrow_serv.requests, "get",
                        lambda *a, **k: type("R", (), {"status_code": 200})())

    borrow_serv.wait_for_server("http://127.0.0.1:8080", str(log), timeout=1, proc=None)


def test_strata_public_url_does_not_depend_on_launcher_liveness(monkeypatch, tmp_path):
    class DeadProc:
        def poll(self):
            return 0

    log = tmp_path / "server.log"
    log.write_text("https://abc123.trycloudflare.com")
    monkeypatch.setattr(borrow_serv, "WORK", str(tmp_path))
    monkeypatch.setattr(borrow_serv, "SERVER_PROC", DeadProc())
    monkeypatch.setattr(borrow_serv.requests, "get",
                        lambda *a, **k: type("R", (), {"status_code": 200})())

    assert borrow_serv.strata_public_url() == "https://abc123.trycloudflare.com"


def test_strata_public_url_warns_when_health_is_unreachable(monkeypatch, tmp_path):
    log = tmp_path / "server.log"
    log.write_text("https://abc123.trycloudflare.com")
    monkeypatch.setattr(borrow_serv, "WORK", str(tmp_path))
    monkeypatch.setattr(borrow_serv.requests, "get",
                        lambda *a, **k: type("R", (), {"status_code": 503})())
    ticks = iter([0, 0, 1000])   # deadline, loop start, loop expiry
    monkeypatch.setattr(borrow_serv.time, "time", lambda: next(ticks))
    monkeypatch.setattr(borrow_serv.time, "sleep", lambda _: None)

    assert borrow_serv.strata_public_url() == "https://abc123.trycloudflare.com"


def test_stop_strata_uses_the_cli_stop_command(monkeypatch, tmp_path):
    binary = tmp_path / "strata"
    binary.write_text("")
    captured = {}
    monkeypatch.setattr(borrow_serv, "STRATA_BIN", str(binary))
    monkeypatch.setattr(borrow_serv, "SERVER_PROC", None)
    monkeypatch.setattr(borrow_serv.subprocess, "run",
                        lambda cmd, **kwargs: captured.update(cmd=cmd))

    borrow_serv.stop_strata()

    assert captured["cmd"] == [str(binary), "launch", "--stop"]
