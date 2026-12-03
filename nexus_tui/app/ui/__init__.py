"""UI sub-package for Nexus TUI.

Groups all Textual-specific files: layout, widgets, screens, stylesheet,
and UI event-handler mixins.
"""

from .markdown import render_markdown_to_text
from .presentation import NexusPresentation
from .screens import (
    ConversationBrowserScreen,
    ModelSwitchRetryScreen,
)
from .widgets import (
    ConfirmationPanel,
    CopyMessageItem,
    InlineTextInputPanel,
    JobItem,
    ModelItem,
    PromptTextArea,
    QuestionItem,
    SafeListView,
    SelectablePanel,
    SlashCommandItem,
)

__all__ = [
    "NexusPresentation",
    "render_markdown_to_text",
    "ConversationBrowserScreen",
    "ConfirmationPanel",
    "ModelSwitchRetryScreen",
    "CopyMessageItem",
    "InlineTextInputPanel",
    "JobItem",
    "ModelItem",
    "PromptTextArea",
    "QuestionItem",
    "SafeListView",
    "SelectablePanel",
    "SlashCommandItem",
]
