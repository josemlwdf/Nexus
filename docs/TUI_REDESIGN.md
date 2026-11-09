Based on your stack (Python, likely using the **Textual** framework given `RichLog`, maintaining a terminal-style scrollback history, and fetching data dynamically via backend APIs), here is a complete, step-by-step design plan to transform your TUI into the Antigravity CLI layout.

---

## 1. Architecture Overview (Python + Textual)

To achieve the hybrid model (traditional terminal scrollback log combined with focused overlays like the conversation browser):

* **Main Viewport (`RichLog`):** Acts as the continuous scrollback history container for standard outputs, tool executions, and logs.
* **Overlays & Modals (`ModalScreen` / Custom Containers):** Rendered conditionally over or below the prompt line when triggering interactive menus (e.g., slash commands or conversation management).
* **Workers (`@work`):** Asynchronously fetch conversations and slash-command options from your backend API to keep the UI responsive.

---

## 2. Phase-by-Phase Implementation Plan

### Phase 1: Static Header & Persistent Divider

* **Header Widget:** Create a custom container combining an ASCII art widget/label on the left and metadata lines on the right (CLI version, user email, quota, active model, and working directory).
* **Divider Line:** Use a fixed horizontal rule widget or a styled static string (`─` repeated) to separate the static header from the active scrollback log and prompt.

### Phase 2: Dynamic Slash-Command Autocomplete Overlay (Image 3)

* **Trigger Detection:** Monitor input changes on the prompt line (`>`). When the user types `/`, toggle visibility of an autocomplete overlay container positioned directly above or below the input line.
* **Component Selection:** Use Textual's `OptionList` or a custom scrollable `ListView` populated dynamically from your backend API.
* **Layout Details:** Format each row with the command name highlighted in bold/accent color (e.g., `/add-dir`) followed by its description. Add a footer counter indicator like `↓ 39 more` if items exceed the visible window height.

### Phase 3: Conversation Browser & Management Screen (Image 2)

* **Tab Switcher:** Implement a horizontal tab component (`CLI`, `Other`) supporting `tab` cycling.
* **Search Filter Input:** Add a text input box (`Type to search conversations...`) that filters the active conversation list in real-time.
* **List Item Actions:** Support contextual inline actions such as deletion prompts (`[Delete? (y/n)]`) and step/time metadata (`327 steps · 7m ago`) mapped to keybindings (`f2` for rename, `f4` for delete).

### Phase 4: Footer Status Bar & Global Keybindings

* **Action Hints Bar:** Render a persistent bottom bar detailing active keyboard shortcuts (`↑/↓ Navigate`, `enter Select`, `tab Switch Tab`, `esc Go back`).
* **Status Indicators:** Right-align contextual indicators displaying the current app state (`plan · Gemini 3.8 Flash · medium`).

---

## 3. Backend API Integration Strategy

* Use Textual’s built-in `@work` decorator to make non-blocking asynchronous calls to your backend API endpoints.
* **Caching:** Cache the list of available slash commands locally on startup, refreshing asynchronously in the background.
* **Lazy Loading:** Fetch conversation history pages dynamically when the conversation browser modal is invoked, showing a loading indicator during fetch operations.

---

Would you like to start by writing the code for the **Slash-Command Autocomplete Overlay** component using Textual?
