from mcp import types

from app.utils.structured_text_parser import structured_from_text_content


def _result(*items):
    return types.CallToolResult(content=list(items))


def _text(text):
    return types.TextContent(type="text", text=text)


def test_first_parseable_text_item_wins():
    result = _result(_text("not json"), _text('{"a": 1}'), _text('{"b": 2}'))
    assert structured_from_text_content(result) == {"a": 1}


def test_non_text_items_are_skipped():
    image = types.ImageContent(type="image", data="AA==", mime_type="image/png")
    assert structured_from_text_content(_result(image, _text("[1, 2]"))) == [1, 2]


def test_no_parseable_text_is_absent_and_result_unchanged():
    result = _result(_text("plain words"))
    assert structured_from_text_content(result) is None
    assert result.structured_content is None
