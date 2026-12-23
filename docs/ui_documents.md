# `std.ui.doc`: screens as data

A *UI document* is a small JSON description of a screen. A program or an AI agent writes it, and the app draws it
with its own widgets and theme. A document holds no code, colours or sizes. Its buttons may only name actions the
app has listed.

The example app is [`examples/ui_doc`](../examples/ui_doc/main.dk):

```sh
dark run ./examples/ui_doc
```

---

## 1. A document

```json
{
  "type": "column",
  "children": [
    { "type": "heading", "text": "Plan: retry failed uploads" },
    { "type": "badge", "text": "No test for the timeout", "tone": "warning" },
    { "type": "progress", "text": "Steps done", "value": 0.4 },
    { "type": "checkbox", "text": "Also add a test", "key": "timeout-test" },
    { "type": "button", "text": "Go ahead", "action": "plan.approve" }
  ]
}
```

Every node is an object with a `type`.

| `type` | Required | Optional | Drawn as |
|---|---|---|---|
| `column` | `children` | | nodes stacked top to bottom |
| `row` | `children` | | nodes side by side |
| `card` | `children` | | a bordered group |
| `heading` | `text` | | a headline |
| `text` | `text` | | body text |
| `code` | `text` | | small text on an inset surface |
| `badge` | `text` | `tone` | a short label |
| `button` | `text`, `action` | `tone` | a button |
| `checkbox` | `text`, `key` | `checked` | a tick box |
| `progress` | `value` | `text` | a bar; `text` is its accessibility label and is not drawn |
| `divider` | | | a line |
| `spacer` | | | flexible space |

- `tone` is `accent` (the default), `neutral`, `success`, `warning` or `danger`.
- `value` is a number from 0 to 1.
- A `key` may be used by one node only.

A document may nest `UI_DOC_MAX_DEPTH` (12) levels and hold `UI_DOC_MAX_NODES` (500) nodes. The length of a
`text` is not limited.

---

## 2. Telling an agent what it may write

`uiDocSchema` returns the rules as plain text, including your actions. Put it in the agent's instructions, so that
they never drift from what the parser accepts.

```dark
actions := ["plan.approve", "plan.stop"]
rules := uiDocSchema(actions.asSlice())
```

---

## 3. Reading and drawing

```dark
screen :: fn() {
    doc := useStateWith(key = "plan") {
        actions := ["plan.approve", "plan.stop"]
        parseUiDoc(PLAN, actions.asSlice()) ?? UiDoc.{ nodes = Vec(UiDocNode).new() }
    }
    if renderDoc(doc, key = "plan") is .some(event) {
        match event.action.view() {
            "plan.approve" => approve(event.checked),
            "plan.stop" => stop(),
            _ => {},
        }
    }
}
```

- `parseUiDoc(json, actions)` returns `Result(UiDoc, Vec(UiDocError))`. A document with any mistake is refused
  whole; nothing is drawn from a half-valid one.
- Keep the document in state. It records which boxes are ticked.
- `renderDoc` returns a `UiDocEvent` in the frame a button is pressed: its `action`, and in `checked` the keys of
  the ticked boxes.
- To show a new version, assign it with `doc.set(next)`. Its ticks come from the new document.
- Give two documents on one screen different `key`s.

---

## 4. Errors

Each error has a `path` into the document and a `message`. All mistakes are reported at once, so an agent can fix
them in one attempt.

```text
$.children[0]: a button has no "color" (it takes: text* action* tone)
$.children[0].action: "git.push" is not an action of this app
$.children[1]: unknown type "video"
```

In a message, `*` marks a required property. Text that is not JSON is reported at `$` with the byte offset.

---

## 5. What a document cannot do

- **Run code.** It holds only the node types above.
- **Choose an action.** A button names an action from your list; your app decides what that action does, and
  whether to ask first.
- **Cover your controls.** There are no overlay, dialog or positioning nodes.
- **Pass for your own UI.** `renderDoc` draws it in a frame labelled "Written by an agent". Change the words with
  `source =`.

A document can still *say* anything, such as a button labelled "Accept all". Treat its text as the agent's claim:
keep approvals that matter in your own UI, outside the frame.

---

## 6. Not there yet

- Binding a property to app data.
- Updating part of a document; send a whole new one.
- Text fields, lists, tables, images and diffs.

---

## 7. Testing a document

The [headless inspector](./ui_inspector.md) shows what was drawn and presses buttons by their labels:

```sh
DARK_UI_INSPECT="settle; click Go ahead; shot after.png; dump" ./examples/ui_doc/build/aarch64-apple-darwin/release/ui_doc
```
