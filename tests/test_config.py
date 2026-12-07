import pytest

from melody_gen.config import CONFIG_PATH, load_config, parse_config


def test_project_config_file_loads():
    load_config.cache_clear()
    cfg = load_config(CONFIG_PATH)
    assert 0 < cfg.similarity.warn_threshold <= 1
    assert cfg.update.github_repo == ""  # 預設留空


def test_defaults_when_sections_missing():
    cfg = parse_config({})
    assert cfg.similarity.warn_threshold == 0.5
    assert cfg.generation.n_candidates == 3


def test_int_is_accepted_for_float():
    assert parse_config({"similarity": {"window_sec": 8}}).similarity.window_sec == 8.0


@pytest.mark.parametrize(
    "data",
    [
        {"similarity": {"warn_threshold": "high"}},
        {"similarity": {"warn_threshold": 1.5}},
        {"similarity": {"window_sec": 0}},
        {"similarity": {"min_notes": 1}},
        {"generation": {"min_pitch": 90, "max_pitch": 60}},
        {"update": {"github_repo": 123}},
        {"similarity": "oops"},
    ],
)
def test_invalid_config_raises_chinese_error(data):
    with pytest.raises(ValueError, match="config.toml"):
        parse_config(data)
