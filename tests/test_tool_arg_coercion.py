"""Unit tests for tool_arg_coercion.coerce_bool_strings (R1)."""

from agent_backend.app.agent.tool_arg_coercion import coerce_bool_strings


def test_git_manage_bool_strings_coerced():
    args = coerce_bool_strings(
        "git_manage",
        {
            "action": "commit",
            "stage_all": "true",
            "diff_reviewed": "false",
            "include_status": "True",
            "message": "x",
        },
    )
    assert args["stage_all"] is True
    assert args["diff_reviewed"] is False
    assert args["include_status"] is True
    assert args["message"] == "x"  # untouched
    assert args["action"] == "commit"


def test_numeric_strings_not_coerced():
    args = coerce_bool_strings(
        "git_manage", {"action": "log", "count": "10", "oneline": "true"}
    )
    assert args["count"] == "10"  # numeric string left as-is
    assert args["oneline"] is True


def test_non_string_values_pass_through():
    args = coerce_bool_strings(
        "git_manage",
        {"stage_all": True, "diff_reviewed": False, "include_status": 1, "all": None},
    )
    assert args["stage_all"] is True
    assert args["diff_reviewed"] is False
    assert args["include_status"] == 1  # int not touched
    assert args["all"] is None


def test_unknown_tool_conventional_keys_coerced():
    args = coerce_bool_strings(
        "some_unregistered_tool",
        {"include_status": "yes", "recursive": "no", "query": "x"},
    )
    assert args["include_status"] is True
    assert args["recursive"] is False
    assert args["query"] == "x"


def test_unknown_tool_unknown_keys_untouched():
    args = coerce_bool_strings("some_tool", {"weird_param": "true", "count": "5"})
    assert args == {"weird_param": "true", "count": "5"}


def test_unrecognized_bool_words_not_guessed():
    args = coerce_bool_strings("git_manage", {"stage_all": "maybe", "all": ""})
    assert args["stage_all"] == "maybe"
    assert args["all"] == ""


def test_none_or_non_dict_args_returned_unchanged():
    assert coerce_bool_strings("git_manage", None) is None
    assert coerce_bool_strings("git_manage", "not-a-dict") == "not-a-dict"
    assert coerce_bool_strings("git_manage", {}) == {}


def test_mcp_prefix_stripped_for_registry_lookup():
    # mcp_nexus_native_git_manage resolves to the git_manage registry entry
    args = coerce_bool_strings(
        "mcp_nexus_native_git_manage", {"include_status": "false"}
    )
    assert args["include_status"] is False


def test_whitespace_and_case_normalized():
    args = coerce_bool_strings(
        "git_manage", {"stage_all": " TRUE ", "diff_reviewed": "Off", "all": "ON"}
    )
    assert args["stage_all"] is True
    assert args["diff_reviewed"] is False
    assert args["all"] is True


def test_never_raises_on_registry_error():
    # Even with an empty tool name the conventional-key fallback applies.
    args = coerce_bool_strings("", {"stage_all": "true"})
    assert args["stage_all"] is True
