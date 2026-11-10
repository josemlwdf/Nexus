"""Role prompt loading and request-only injection tests."""

import pytest

import agent_backend.app.agent.loop as loop
from agent_backend.app.prompts import load_agent_prompts
from agent_backend.app.agent.loop import run_agent_loop


def test_prompt_file_loads_both_labeled_sections(tmp_path):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "prompts.md").write_text(
        "## main_agent\nCoordinator prompt.\n\n## subagent\nChild prompt.\n",
        encoding="utf-8",
    )
    prompts = load_agent_prompts(str(tmp_path / "config.json"))
    assert prompts == {"main_agent": "Coordinator prompt.", "subagent": "Child prompt."}


@pytest.mark.parametrize("role,prompt_text", [("main_agent", "Main identity."), ("subagent", "Child identity.")])
def test_identity_prompt_is_sent_but_not_persisted(monkeypatch, role, prompt_text):
    requests = []

    def completion(**kwargs):
        requests.append(kwargs["messages"])
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

    monkeypatch.setattr(loop, "completion", completion)
    history = [{"role": "user", "content": "resume this"}]
    result = run_agent_loop(
        prompt="resume this", history=history, agent_prompt=prompt_text,
        is_parent_agent=(role == "main_agent"),
    )
    assert requests[0][0] == {"role": "system", "content": prompt_text}
    assert result["history"][0] == {"role": "user", "content": "resume this"}
    assert result["history"][1]["content"] == "done"
    assert all(item.get("content") != prompt_text for item in result["history"])


@pytest.mark.parametrize("content,match", [("", "missing section"), ("## main_agent\nOnly one.", "missing section")])
def test_malformed_prompt_file_fails_clearly(tmp_path, content, match):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "prompts.md").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_agent_prompts(str(tmp_path / "config.json"))


def test_missing_prompt_file_fails_clearly(tmp_path):
    with pytest.raises(ValueError, match="Unable to load agent prompts"):
        load_agent_prompts(str(tmp_path / "config.json"))
