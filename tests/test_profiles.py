import io
import tarfile

import pytest

import borrow_serv


def test_default_profile_selects_its_engine_and_model():
    assert borrow_serv.PROFILE == "inkling-mini"
    profile = borrow_serv.PROFILES["inkling-mini"]
    assert profile.engine == "llamacpp"
    assert profile.model["repo"] == "unsloth/Inkling-2-Mini-GGUF"
    assert profile.model["quant"] == "UD-Q4_K_M"
    assert profile.min_vram_gb == 24
    assert borrow_serv.profile_order(32)[0] == "inkling-mini"


def test_strata_profile_is_drop_in(monkeypatch):
    monkeypatch.setattr(borrow_serv, "PROFILE", "inkling-mini-strata")
    profile = borrow_serv.PROFILES["inkling-mini-strata"]
    assert profile.engine == "strata"
    assert profile.model == {"family": "inkling-2-mini", "model": "sq-10"}
    assert borrow_serv.get_engine(profile.engine).name == "strata"
    assert borrow_serv.profile_order(32)[0] == "inkling-mini-strata"


def test_all_profiles_fit_kaggle_t4_and_declare_their_engine():
    for name, profile in borrow_serv.PROFILES.items():
        assert profile.engine in borrow_serv.ENGINES, name
        assert 0 < profile.ctx <= 262144, name
        assert 0 <= profile.min_vram_gb <= 32, name
        required = {"family", "model"} if profile.engine == "strata" else {"repo", "quant"}
        assert required <= set(profile.model), name


def test_strata_profiles_cover_the_t4_catalog():
    models = {(p.model["family"], p.model["model"])
              for p in borrow_serv.PROFILES.values() if p.engine == "strata"}
    assert {("coder", "iq1_m"), ("qwen", "q2_0"), ("qwen", "iq2_xs"),
            ("qwen36", "ud-q4_k_xl"), ("inkling-2-mini", "sq-10"),
            ("inkling-2-mini", "sq-15"), ("inkling-2-mini", "sq-20")} <= models


def test_tuned_context_profiles_for_dual_t4():
    llama_200k = borrow_serv.PROFILES["inkling-mini-200k"]
    assert llama_200k.ctx == 204800
    assert llama_200k.engine_args == ("-b", "512", "-ub", "128", "-np", "1")
    assert borrow_serv.PROFILES["inkling-mini-256k"].ctx == 262144

    strata_200k = borrow_serv.PROFILES["inkling-mini-strata-200k"]
    assert strata_200k.engine == "strata"
    assert strata_200k.ctx == 204800
    assert {"--vision", "off", "--parallel", "1"} <= set(strata_200k.engine_args)
    assert "--kv" not in strata_200k.engine_args
    assert borrow_serv.PROFILES["qwen36-35b-strata-128k"].ctx == 131072
    assert borrow_serv.PROFILES["qwen-flash-coder-strata-64k"].ctx == 65536
    assert "--kv" not in borrow_serv.PROFILES["qwen-flash-coder-strata-64k"].engine_args

    split = borrow_serv.PROFILES["inkling-mini-strata-200k-split"]
    assert {"--gpu", "0,1", "--split-engine", "on"} <= set(split.engine_args)
    assert "--tune" not in split.engine_args


def test_selected_strata_fork_is_t4_validated(monkeypatch):
    assert borrow_serv.STRATA_FORK == "ninnix-sok"
    assert borrow_serv.STRATA_FORKS["ninnix-sok"]["repo"] == "Ninnix/sok"
    assert borrow_serv.strata_install_url().endswith("/install.sh")
    monkeypatch.setattr(borrow_serv, "STRATA_INSTALL_OVERRIDE", "https://example.test/fork.sh")
    assert borrow_serv.strata_install_url() == "https://example.test/fork.sh"
    monkeypatch.setattr(borrow_serv, "STRATA_INSTALL_OVERRIDE", "")
    monkeypatch.setattr(borrow_serv, "STRATA_FORK", "missing")
    with pytest.raises(RuntimeError, match="Unknown Strata fork"):
        borrow_serv.strata_install_url()


def test_inkling_runtime_uses_prebuilt_without_compiling(tmp_path, monkeypatch):
    monkeypatch.setattr(borrow_serv, "WORK", str(tmp_path))
    monkeypatch.setattr(borrow_serv, "SERVER_BIN", None)
    archive = tmp_path / borrow_serv.INKLING_RUNTIME_ASSET
    payload = b"fake binary"
    with tarfile.open(archive, "w:gz") as bundle:
        member = tarfile.TarInfo("build/bin/llama-server")
        member.size = len(payload)
        bundle.addfile(member, io.BytesIO(payload))

    monkeypatch.setattr(borrow_serv, "download_runtime_archive", lambda path: None)
    monkeypatch.setattr(borrow_serv, "cuda_check", lambda binary: (True, "CUDA0: Tesla T4"))
    monkeypatch.setattr(borrow_serv, "build_llama_cpp", lambda arch: (_ for _ in ()).throw(
        AssertionError("Inkling startup must not compile llama.cpp")))

    borrow_serv.setup_llama_cpp("75", require_inkling=True)
    assert borrow_serv.SERVER_BIN.endswith("/build/bin/llama-server")
    assert (tmp_path / f"inkling-llama-{borrow_serv.INKLING_RUNTIME_TAG}" /
            "build/bin/llama-server").read_bytes() == payload
