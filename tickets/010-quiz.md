# 010: Quiz state machine (pure C#)

Status: done (PR #12)
Needs first: none (001 is merged)

## Goal
The logic behind "quiz me": pick a structure, mark a spoken guess right or wrong (lenient about hemispheres and speech-to-text slips), keep score, and never repeat a structure until the pool runs out. The voice agent's `quiz_start` / `quiz_answer` tools (ticket 011) call this. Unity glue then highlights `Current.Target` **without a label**.

## Owns (create or modify only these)
- `unity/Assets/Scripts/Core/Scene/Quiz.cs`: `Quiz`, `QuizQuestion`, `QuizAnswer`, `AnswerKind`
- `unity-tests/Scene/QuizTests.cs`

## Reads (don't modify)
- `unity/Assets/Scripts/Core/Brain/NameResolver.cs`: resolve both the scope and the guess through it
- `unity/Assets/Scripts/Core/Brain/Manifest.cs`
- `unity/Assets/Scripts/Core/Scene/ViewState.cs`: the style of results (short speakable `Message`, nothing throws on user input)
- `unity-tests/fixtures/manifest_sub-01_brain.json`: the test data
- AGENTS.md → Tickets (C# rules)

## Output (the contract)
```csharp
namespace OpenNeuro.Core.Scene {
  public enum AnswerKind { Correct, CorrectSideMissing, WrongSide, Wrong, TooBroad, NotUnderstood, NoQuestion }

  public sealed class QuizQuestion {
    public bool Ok;                 // false: the scope matched nothing usable
    public StructureInfo Target;    // null when !Ok
    public int Number;              // 1-based question number in this quiz
    public string Message;          // speakable: "Question 3. Which structure is highlighted?" or why it failed
  }

  public sealed class QuizAnswer {
    public AnswerKind Kind;
    public bool Counted;            // true when the answer was scored (Correct, CorrectSideMissing, WrongSide, Wrong)
    public StructureInfo Target;    // the true answer (null for NoQuestion)
    public string Message;          // speakable, includes the true name when Counted
    public int Correct;             // score after this answer
    public int Asked;
  }

  public sealed class Quiz {
    public Quiz(IReadOnlyList<StructureInfo> structures, int seed);
    public QuizQuestion Start(string scope = null);   // resets the score; null/empty scope = default pool
    public QuizQuestion Next();                        // next question in the same pool
    public QuizAnswer Answer(string guess);
    public QuizQuestion Current { get; }               // null before Start
    public int Correct { get; }
    public int Asked { get; }
    public string Score { get; }                       // "3 out of 5"
  }
}
```

## Behaviour
1. **Pool.** The default pool is every structure whose group is `subcortical`, `ventricle`, `cerebellum`, `brainstem` or `cortex`, excluding names containing `medialwall`, `choroid-plexus` or `WM-hypointensities`. With a scope, resolve it with `NameResolver`. Exact/Name/Group/Lobe/Prefix matches give the pool (the same exclusions apply). Fuzzy or None → `Ok = false`, `Message = "I don't know the scope \"<scope>\"."`, and nothing about the existing quiz changes. A pool of 0 after exclusions → same failure.
2. **Order:** shuffle the pool with `new System.Random(seed)` (Fisher–Yates) and deal from it. When it's used up, reshuffle (same Random instance), making sure the first new question isn't the one just asked (when the pool has more than one structure). This is deterministic for a given seed.
3. **Answering** `Answer(guess)` while a question is open (Target T):
   - Resolve `guess` with `NameResolver`. A Fuzzy result whose **first** suggestion has T's core (the name without its hemisphere prefix) is treated as a Name match whose matches are all the suggestions with that core. This covers speech-to-text slips: "hipocampus" → both hippocampi, and "left hipocampus" → the left one, because the resolver already applied the hemisphere word. Any other Fuzzy result is NotUnderstood.
   - Exactly T → `Correct`.
   - Matches include T, and every match has T's core (e.g. "hippocampus" → both sides) → `CorrectSideMissing`. Counted as correct. Message names the side: `"Yes, the left one: Left-Hippocampus."`
   - Matches are only T's twin (same core, other hemisphere) → `WrongSide`. Counted as wrong. `"Right structure, wrong side: it's Left-Hippocampus."`
   - Group or Lobe match (even one containing T) → `TooBroad`, not counted, and the question stays open. `"That's a whole group. Which structure exactly?"`
   - None, or any other Fuzzy result → `NotUnderstood`, not counted, and the question stays open.
   - Anything else → `Wrong`, counted. `"No, that's Left-Hippocampus."`
   - A counted answer closes the question (`Current` becomes null until `Next()`).
4. `Answer` with no open question → `NoQuestion`, with `"There's no question open. Say quiz me to start."`
5. `Next()` before `Start` behaves like `Start(null)`.
6. Nothing throws on any string input, including null and empty.

## Tests (must pass with `dotnet test unity-tests`)
Use the sub-01 fixture manifest.
- Default pool size equals the fixture count of the five groups minus exclusions (compute it in the test from the fixture, and also assert no `medialwall`/`choroid-plexus` names appear while dealing a whole pool).
- Same seed → same sequence of targets for 10 questions; different seeds → different sequences (for seeds 1 and 2).
- No repeats within one pass of the pool (scope `ventricles`: 8 in the group, 6 after removing both choroid plexuses).
- After reshuffle, the first question differs from the last one of the previous pass (scope with 2 structures, e.g. `hippocampus`, 20 questions).
- Scope `frontal lobe` → all targets are frontal cortex patches. Scope `spleen` → `Ok == false`, and the earlier quiz's score is unchanged.
- Answer kinds, forcing the target via the scope `left hippocampus` (pool of 1):
  - `"left hippocampus"` → Correct
  - `"hippocampus"` → CorrectSideMissing
  - `"right hippocampus"` → WrongSide
  - `"hipocampus"` → CorrectSideMissing
  - `"subcortical"` → TooBroad (not counted, still open)
  - `"blah"` → NotUnderstood
  - `"thalamus"` → Wrong
- Score: after Correct, Wrong, CorrectSideMissing → `Score == "2 out of 3"`.
- `Answer` before Start → NoQuestion. `Answer(null)` with a question open → NotUnderstood.

## Out of scope
- Highlighting, camera, UI and voice wiring (ticket 011 and the Unity glue)
- Spaced repetition or difficulty levels

## Done when
- `dotnet test unity-tests` passes, with the output in the PR
- No `UnityEngine` references, and no `System.Random` shared across Quiz instances
