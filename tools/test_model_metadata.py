"""docs/models/catalog.json: well formed, with one entry for every official built-in model name."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = json.loads((ROOT / "docs/models/catalog.json").read_text(encoding="utf-8"))["models"]
KEYS = {"id", "name", "type", "maxContext", "input", "maxGpus", "expertsInRam", "pack", "guide"}
OFFICIAL_BY_ARCH = {
    "qwen4exp": {"Qwen4-35B-A3B"},
    "nemochonk": {"NemoChonk-Nano-95B-A7B", "NemoChonk-Flash-422B-A24B"},
    "muse_glimmer": {"Muse-Glimmer-1.5-30B-NVFP4"},
    "hy4flash": {"Hy4.1-flash"},
    "inkling2": {"Inkling-2-Mini"},
}
OFFICIAL_MODEL_NAMES = {name for names in OFFICIAL_BY_ARCH.values() for name in names}


def builtin_arches():
    cmake = (ROOT / "cmake/models.cmake").read_text(encoding="utf-8")
    match = re.search(r"set\(MOENGINE_BUILTIN_MODELS\s+([^)]+)\)", cmake)
    assert match, "cmake/models.cmake: no MOENGINE_BUILTIN_MODELS"
    return set(match.group(1).split())


def test_moengine_models_defaults_to_all():
    cmake = (ROOT / "cmake" / "models.cmake").read_text(encoding="utf-8")
    assert re.search(r'set\(MOENGINE_MODELS "all" CACHE STRING', cmake)


def engine_names(arch=None):
    adapters = [ROOT / "src/models" / arch / "adapter.cpp"] if arch else (ROOT / "src/models").glob("*/adapter.cpp")
    names = set()
    for adapter in adapters:
        body = re.search(r"model_name\(const core::Json&[^)]*\) const override \{(.*?)\}", adapter.read_text(encoding="utf-8"), re.S)
        assert body, f"{adapter}: no model_name"
        names |= set(re.findall(r'"([A-Z][\w.-]*)"', body.group(1)))
    return names


def test_one_entry_per_official_engine_model():
    ids = [m["id"] for m in MODELS]
    assert len(ids) == len(set(ids))
    # Compatibility-only adapter names and serving dialects are not public catalog entries.
    assert builtin_arches() == set(OFFICIAL_BY_ARCH)
    assert set(ids) == OFFICIAL_MODEL_NAMES
    for arch, expected in OFFICIAL_BY_ARCH.items():
        assert expected <= engine_names(arch), arch


def test_entries():
    for m in MODELS:
        assert set(m) == KEYS, m["id"]
        assert m["type"] in ("moe", "dense"), m["id"]
        assert m["input"][0] == "text" and set(m["input"]) <= {"text", "image", "video", "audio"}, m["id"]
        assert m["maxContext"] > 0 and m["maxGpus"] >= 1 and isinstance(m["expertsInRam"], bool), m["id"]
        assert m["pack"] is None or m["pack"].startswith("https://huggingface.co/"), m["id"]
        assert (ROOT / "docs/models" / m["guide"]).is_file(), m["id"]
