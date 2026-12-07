# NNN: short title

Status: open | in progress (branch `ticket/NNN-short-name`) | in review (PR #) | done
Needs first: none | ticket numbers that must be merged before this starts

## Goal
One or two sentences: what exists after this ticket that didn't before, and who uses it next.

## Owns (create or modify only these)
- `path/to/file.py`
- `tests/test_file.py`
- `tests/fixtures/<name>/`

## Reads (don't modify)
- `path/to/helper.py`: what to reuse from it

## Input
Format, units and frame, and a fixture that shows it.

## Output (the contract)
The exact shape other tickets depend on: JSON with field names and units, file layout and byte order, or function/C# signatures. Give an example.

## Behaviour
Numbered rules, including edge cases and what to refuse (with the error message's gist).

## Tests (must pass with `python -m pytest -q tests` / `dotnet test unity-tests`)
- named cases with expected results

## Out of scope
What not to build, even if it's tempting.

## Done when
- the command that passes
- what the reviewer checks by eye
