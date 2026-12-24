## Editing & Verification Rules
- Always call `read` on the target line range immediately before calling `edit` so `oldString` matches exact indentation and whitespace.
- Keep `edit` blocks small (10–40 lines). Never rewrite whole files when a targeted `edit` works.
- After modifying any file, run the project's build, typecheck, or test command via `shell` before finishing the task.
- Never stop after explaining a fix; apply all edits and verify they pass before ending your turn.

## Debugging & Loop Prevention
- If the same error (such as a ReferenceError, import error, or type error) occurs twice in a row, STOP editing the current file.
- Use `grep` or `glob` to locate where the symbol is actually defined, exported, or scoped across the project before making a third attempt.
- Never guess variable names or module paths; verify them with `read` or `grep` first.

## Enviroment testing
- On Linux, using system python for testing must be avoided. The project includes a python enviroment under .venv.
- play.py has `--smoke` and `--perf` flags that can be used for testing.