from app.utils.schema_patch import merge_schema


def test_objects_merge_and_other_values_replace():
    base = {
        "type": "object",
        "required": ["a"],
        "properties": {"a": {"type": ["string", "null"]}},
    }
    patch = {
        "required": ["a", "b"],
        "properties": {"a": {"type": "string", "minLength": 1}},
    }

    merged = merge_schema(base, patch)

    assert merged == {
        "type": "object",
        "required": ["a", "b"],
        "properties": {"a": {"type": "string", "minLength": 1}},
    }
    assert base["properties"]["a"] == {"type": ["string", "null"]}


def test_a_key_missing_from_the_base_is_added():
    assert merge_schema({"type": "object"}, {"anyOf": [{"required": ["x"]}]}) == {
        "type": "object",
        "anyOf": [{"required": ["x"]}],
    }
