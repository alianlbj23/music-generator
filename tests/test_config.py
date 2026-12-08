import pytest

from melody_gen.config import CONFIG_PATH, load_config, parse_config


def test_project_config_file_loads():
    load_config.cache_clear()
    cfg = load_config(CONFIG_PATH)
    assert 0 < cfg.similarity.warn_threshold <= 1
    # 選單用這個網址檢查更新，必須是可解析的 GitHub repo
    from melody_gen.updater import parse_repo

    assert parse_repo(cfg.update.github_repo) == ("alianlbj23", "music-generator")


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


def test_local_config_overrides_project_config(tmp_path):
    base = tmp_path / "config.toml"
    local = tmp_path / "config.local.toml"
    base.write_text("[similarity]\nwarn_threshold = 0.5\nwindow_sec = 8.0\n", encoding="utf-8")
    local.write_text("[similarity]\nwarn_threshold = 0.6\n", encoding="utf-8")
    cfg = load_config.__wrapped__(base, local)
    assert cfg.similarity.warn_threshold == 0.6
    assert cfg.similarity.window_sec == 8.0  # 沒覆寫的欄位沿用 config.toml


def test_local_config_is_optional(tmp_path):
    base = tmp_path / "config.toml"
    base.write_text("[generation]\nn_candidates = 4\n", encoding="utf-8")
    cfg = load_config.__wrapped__(base, tmp_path / "missing.toml")
    assert cfg.generation.n_candidates == 4


@pytest.mark.parametrize(
    "gen",
    [
        {"n_candidates": 0},
        {"n_candidates": 6},
        {"length_sec": 0.0},
        {"length_sec": 120.0},
        {"top_p": 0.5},
        {"top_p": 1.5},
        {"max_seed_sec": 0.0},
    ],
)
def test_generation_config_ranges_are_validated(gen):
    with pytest.raises(ValueError, match="config.toml"):
        parse_config({"generation": gen})


def test_server_defaults():
    s = parse_config({}).server
    assert (s.port, s.https, s.max_upload_mb) == (7860, True, 200)


def test_server_section_is_read():
    s = parse_config({"server": {"port": 8443, "https": False, "max_upload_mb": 50}}).server
    assert (s.port, s.https, s.max_upload_mb) == (8443, False, 50)


@pytest.mark.parametrize(
    "data",
    [
        {"server": {"port": 80}},  # 特權埠
        {"server": {"port": 70000}},
        {"server": {"port": "7860"}},
        {"server": {"port": True}},
        {"server": {"https": "yes"}},
        {"server": {"https": 1}},
        {"server": {"max_upload_mb": 0}},
        {"server": {"max_upload_mb": 5000}},
    ],
)
def test_invalid_server_config_raises_chinese_error(data):
    with pytest.raises(ValueError, match="config.toml"):
        parse_config(data)


def test_generation_quality_defaults():
    g = parse_config({}).generation
    assert g.top_p == 0.90
    assert g.oversample == 3
    assert g.align_keys is True


@pytest.mark.parametrize("gen", [{"oversample": 0}, {"oversample": 6}, {"align_keys": "yes"}])
def test_generation_quality_settings_are_validated(gen):
    with pytest.raises(ValueError, match="config.toml"):
        parse_config({"generation": gen})
