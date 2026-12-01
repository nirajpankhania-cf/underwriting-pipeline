"""Proves the CI pipeline runs. Delete once the first real test exists."""

import underwriting


def test_package_imports():
    assert underwriting.__doc__
