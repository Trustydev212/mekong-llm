import mekong


def test_package_has_version() -> None:
    assert isinstance(mekong.__version__, str)
    assert mekong.__version__.count(".") == 2
