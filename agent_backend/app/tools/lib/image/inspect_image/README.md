# `inspect_image`

## Purpose

Send a workspace image to a configured vision-capable LLM and return its answer.

## When and how to call it

Call through `invoke_tool` with `tool_name="inspect_image"`.

## Parameters

```json
{
  "properties": {
    "image_path": {
      "description": "Workspace-relative image file path to inspect. (Required: True)",
      "minLength": 1,
      "type": "string"
    },
    "prompt": {
      "description": "Question or instruction to answer about the image. (Required: True)",
      "type": "string"
    },
    "output_mode": {
      "default": "concise",
      "description": "Output verbosity: concise returns a direct 1-3 sentence answer, detailed allows longer structured output. (Required: False)",
      "enum": ["concise", "detailed"],
      "type": "string"
    }
  },
  "required": ["image_path", "prompt"]
}
```

## Backend priority

1. `ANTHROPIC_API_KEY` → Anthropic API (model from `SUBAGENT_MODEL_ANTHROPIC`, default `claude-3-5-haiku-latest`)
2. `OPENAI_API_KEY` → OpenAI API (model from `SUBAGENT_MODEL_OPENAI`, default `gpt-4o-mini`)
3. `SUBAGENT_MODEL_LOCAL` set → Ollama at `http://127.0.0.1:11434/v1`

Returns `status="unavailable"` when none of the above are configured.
