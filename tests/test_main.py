import pytest

from sam_particle_counter import __main__ as launcher
from sam_particle_counter import __version__, environment, sam2_model
from sam_particle_counter.environment import DeviceReport


@pytest.fixture(autouse=True)
def isolate_project_settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


def test_sam3_preference_reports_the_device_but_does_not_download_sam2(
    monkeypatch, tmp_path, capsys
):
    (tmp_path / "sam_particle_counter.yaml").write_text(
        "segmentation:\n  model: sam3\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        environment, "current_device_report", lambda: DeviceReport("cuda", "On the GPU.")
    )
    monkeypatch.setattr(sam2_model, "ensure_checkpoint", lambda notify: pytest.fail("SAM2"))
    launcher._prepare()
    out = capsys.readouterr().out
    assert out.startswith("On the GPU.\n") and "SAM 3" in out


def test_version_flag_prints_the_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        launcher.main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == __version__
    assert __version__ != "unknown"


def test_check_prints_the_report_and_exits(monkeypatch, capsys):
    monkeypatch.setattr(environment, "report_lines", lambda: ["line one", "line two"])
    launcher.main(["--check"])
    assert capsys.readouterr().out == "line one\nline two\n"


def test_prepare_reports_the_device_and_fetches_the_checkpoint(monkeypatch, capsys):
    monkeypatch.setattr(
        environment, "current_device_report", lambda: DeviceReport("cuda", "On the GPU.")
    )
    fetched = []
    monkeypatch.setattr(sam2_model, "ensure_checkpoint", lambda notify: fetched.append(notify))
    launcher._prepare()
    assert capsys.readouterr().out == "On the GPU.\n"
    assert len(fetched) == 1


def test_prepare_problems_do_not_stop_the_app(monkeypatch, capsys):
    def offline(notify):
        raise OSError("no network")

    monkeypatch.setattr(
        environment, "current_device_report", lambda: DeviceReport("cpu", "On the CPU.")
    )
    monkeypatch.setattr(sam2_model, "ensure_checkpoint", offline)
    launcher._prepare()
    assert "no network" in capsys.readouterr().err
