from textwrap import dedent
import pytest

def test_import() -> None:
    import amzn_rufus_gen  # type: ignore # noqa: F401
