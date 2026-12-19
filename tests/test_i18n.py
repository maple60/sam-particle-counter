"""The panel's texts exist in every language and fill in the same values."""

import pytest

from sam_particle_counter import i18n


@pytest.mark.parametrize("key", sorted(i18n.TEXTS))
def test_every_text_is_in_every_language_with_the_same_placeholders(key):
    entry = i18n.TEXTS[key]
    assert set(entry) == set(i18n.LANGUAGES)
    english = i18n.placeholders(entry["en"])
    for language, text in entry.items():
        assert text.strip(), (key, language)
        assert i18n.placeholders(text) == english, (key, language)


@pytest.mark.parametrize("key", sorted(i18n.TEXTS))
def test_texts_can_be_printed_on_a_japanese_windows_console(key):
    # napari prints messages to the console, which is cp932 on Japanese Windows
    # when the output is redirected; a character it lacks raises an error there.
    for text in i18n.TEXTS[key].values():
        text.encode("cp932")


def test_texts_follow_the_chosen_language():
    try:
        i18n.set_language("ja")
        assert i18n.tr("run", model="SAM2") == "SAM2 を実行"
        assert i18n.tr("fix.count", count=3, model="SAM2", automatic=4) == "粒の数: 3（SAM2 の結果は 4）"
        i18n.set_language("fr")  # not available
        assert i18n.get_language() == "en"
        assert i18n.tr("run", model="SAM2") == "Run SAM2"
    finally:
        i18n.set_language("en")


@pytest.mark.parametrize(
    "name, language",
    [
        ("ja_JP", "ja"),
        ("ja-JP", "ja"),
        ("ja_JP.UTF-8", "ja"),
        ("Japanese_Japan", "ja"),
        ("en_US", "en"),
        ("de_DE", "en"),
        ("", "en"),
    ],
)
def test_language_from_the_computer_locale(name, language):
    assert i18n.language_from_locale(name) == language


def test_environment_variable_overrides_the_computer_language(monkeypatch):
    monkeypatch.setenv(i18n.LANGUAGE_ENV, "ja")
    assert i18n.system_language() == "ja"
    monkeypatch.setenv(i18n.LANGUAGE_ENV, "EN")
    assert i18n.system_language() == "en"


def test_settings_language_is_used_unless_the_environment_forces_one(monkeypatch):
    monkeypatch.delenv(i18n.LANGUAGE_ENV, raising=False)
    monkeypatch.setattr(i18n, "system_language", lambda: "en")
    assert i18n.choose_language("ja") == "ja"
    assert i18n.choose_language(i18n.LANGUAGE_AUTO) == "en"
    assert i18n.choose_language("fr") == "en"  # not available: the computer's

    monkeypatch.setenv(i18n.LANGUAGE_ENV, "en")
    assert i18n.choose_language("ja") == "en"
