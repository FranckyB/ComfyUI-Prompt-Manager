# Repository Guidelines

## Linked Add-ons

**ComfyUI-FBnodes**, **ComfyUI-Prompt-Manager** and **ComfyUI-H3RefModPicker** share one UI. Check shared changes across all three, together and independently.

Maintain identical `AGENTS.md` files. Edit the FBnodes copy and copy it separately to both siblings. FBnodes also owns `js/fbui/`, `js/file_browser.js` and `docs/UI_RULES.md`. Bump `KIT_VERSION` for kit CSS changes. Sync shared UI from FBnodes with `python tools/sync_fbui.py ../ComfyUI-Prompt-Manager ../ComfyUI-H3RefModPicker`. Keep `js/path_browser.js` pack-specific.

## Development and Handoff

Work and verify **only in ComfyUI-Dev**. Never inspect, run or modify the separate ComfyUI checkout. Start with `git status -sb`, `git log -1 --oneline` and `PROGRESS.md` where present. After substantive work, update existing handoffs with decisions, cross-repository changes, automated results, live generation results and outstanding checks.

Run `python main.py` from the ComfyUI-Dev root in its environment. Restart after Python edits and refresh after JavaScript edits.

## Structure and Style

Register `nodes/` classes in `__init__.py`. Keep helpers in `py/`, extensions in `js/`, translations in `locales/` and workflows in `example_workflows/`. Review both Python and JavaScript when changing pickers.

Use four-space Python indentation, snake_case functions and PascalCase classes. Use camelCase JavaScript functions and UPPER_SNAKE_CASE constants.

## UI and Workflow Compatibility

Read [UI rules](docs/UI_RULES.md) before UI changes.

- **Preserve 2:3 portrait previews** on Visual LoRA Picker and Visual RefMod Picker. Retain `thumbnailRatio: PORTRAIT_RATIO` for grid and tile thumbnails. Leave lists and other browsers unchanged.
- Use one DOM `mountCard`, theme tokens and `.fbui-stage` with final output captions. Avoid canvas hooks and private APIs.
- Keep shared `.js` modules side-effect free on import. Chain callbacks. Use `toast()`, `notifyChange()` and `api.fetchApi`.
- Append Python inputs only. Preserve IDs, names, order and sockets. Register breaking changes separately and retain deprecated classes.
- Use `hideWidget` without splicing. Assign linkable widgets to rows or panels. Set `serialize = false` on JS-added widgets.

## Testing

Reserve `test/` for personal work. Add automated regressions exclusively under `tests/`. Run applicable suites from each add-on root when present.

- `python -m unittest discover -s tests -p 'test_*.py'`
- `node --test tests/*.test.mjs`

Verify each conversion preserves `widgets_values` through configure and serialize using fixtures. Check Classic and Nodes 2.0. Maintainers verify saved workflows. Never access `user/`.

## Commits and Pull Requests

Use short, feature-specific subjects. Describe changes, linked issues, test results and migrations. Include before-and-after screenshots for UI changes.
