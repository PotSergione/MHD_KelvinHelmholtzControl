from bout_control.cli import parse_shape


def test_parse_shape():
    assert parse_shape("16,1,8") == (16, 1, 8)
