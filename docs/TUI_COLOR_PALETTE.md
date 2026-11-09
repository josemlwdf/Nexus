# TUI Color Palette

The Nexus TUI uses a dark, high-contrast palette with lime for primary actions
and distinct colors for status and errors. All palette values are defined in
[`nexus_tui/app/nexus.tcss`](../nexus_tui/app/nexus.tcss). Python Rich rendering
resolves named palette tokens from that stylesheet; it does not define a
separate set of colors.

| Color | Hex | Use |
| --- | --- | --- |
| Background | `#0F121C` | Main screen and log background |
| Primary accent | `#95EC00` | Selected items, cursor, progress, primary emphasis, and assistant model names |
| Gold | `#D4AF37` | System message names |
| Error / critical warning | `#FF4F58` | Errors and critical warnings |
| Status purple | `#7F64AF` | Status bars, session status, and assistant role labels such as `NEXUS` |
| Subtle grey | `#5A6772` | Inactive text, hints, and metadata |

Distinct charcoal surfaces and borders, plus light foreground text, complement
these core colors. Keep widget rules mapped to palette variables rather than
adding raw color literals. Palette changes affect colors only; they do not
change the TUI form's layout or behavior.

The body of a `send_message` tool notice uses bright text so user-facing updates
remain white rather than using the violet parameter-highlight color.
