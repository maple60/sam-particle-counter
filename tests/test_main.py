import pytest

from sam_particle_counter import __version__
from sam_particle_counter.__main__ import main


def test_version_flag_prints_the_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == __version__
    assert __version__ != "unknown"
