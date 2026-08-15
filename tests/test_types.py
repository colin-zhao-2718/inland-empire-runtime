"""Branded id tests.

`UserId`/`ThoughtId` are compile-time brands: mypy enforces them in checked
modules, and at runtime they are transparent `str` values — behavior must not
change at any seam.
"""

from inland_empire.types import ThoughtId, UserId, as_thought_id, as_user_id


def test_brands_are_runtime_transparent_strings():
    user_id = as_user_id("u-123")
    assert isinstance(user_id, str)
    assert user_id == "u-123"
    assert f"{user_id}" == "u-123"


def test_thought_id_brand():
    thought_id = as_thought_id("t-456")
    assert thought_id == "t-456"
    assert UserId("x") + ":" + ThoughtId("y") == "x:y"


def test_branded_values_interoperate_with_plain_strings():
    # no runtime cost: any string API accepts a branded value
    key = f"{UserId('u')}:{ThoughtId('t')}:advance_thought_research"
    assert key == "u:t:advance_thought_research"
