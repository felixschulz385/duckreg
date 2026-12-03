"""Tests for package version metadata."""

from duckreg import __version__, get_version, get_version_info


def test_version_exports():
    assert isinstance(__version__, str)
    assert len(__version__) > 0
    assert get_version() == __version__
    info = get_version_info()
    assert info["version"] == __version__
    assert "git_commit" in info
