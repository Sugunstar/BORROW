import io
import tarfile

import qwen_serv


def test_inkling_is_default_and_uses_supported_gguf():
    assert qwen_serv.MODEL_CHOICE == "inkling_mini"
    preset = qwen_serv.PRESETS["inkling_mini"]
    assert preset["repo"] == "unsloth/Inkling-2-Mini-GGUF"
    assert preset["quant"] == "UD-Q4_K_M"
    assert qwen_serv.preset_order(32)[0] == "inkling_mini"


def test_inkling_runtime_uses_prebuilt_without_compiling(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen_serv, "WORK", str(tmp_path))
    archive = tmp_path / qwen_serv.INKLING_RUNTIME_ASSET
    payload = b"fake binary"
    with tarfile.open(archive, "w:gz") as bundle:
        member = tarfile.TarInfo("build/bin/llama-server")
        member.size = len(payload)
        bundle.addfile(member, io.BytesIO(payload))

    monkeypatch.setattr(qwen_serv, "download_runtime_archive", lambda path: None)
    monkeypatch.setattr(qwen_serv, "cuda_check", lambda binary: (True, "CUDA0: Tesla T4"))
    monkeypatch.setattr(qwen_serv, "build_llama_cpp", lambda arch: (_ for _ in ()).throw(
        AssertionError("Inkling startup must not compile llama.cpp")))

    qwen_serv.setup_llama_cpp("75")
    assert qwen_serv.SERVER_BIN.endswith("/build/bin/llama-server")
    assert (tmp_path / f"inkling-llama-{qwen_serv.INKLING_RUNTIME_TAG}" /
            "build/bin/llama-server").read_bytes() == payload
