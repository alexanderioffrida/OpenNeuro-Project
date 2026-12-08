# 011: Voice tool definitions and router (pure C#)

Status: done (PR #13)
Needs first: none (the quiz tools go through an interface, so 010 can land in either order)

## Goal
One place that turns an ElevenLabs **client tool call** (a tool name plus JSON parameters) into a call on the scene, and returns the string the agent says. It also has `voice/tools.json`, the tool definitions pasted into the ElevenLabs agent, and a test that keeps the two in sync. Whatever transport we end up using (the ElevenLabs Unity SDK, or our own WebSocket client), the Unity adapter only does `reply = router.Handle(name, json)` and sends `reply` back.

## Owns (create or modify only these)
- `unity/Assets/Scripts/Core/Voice/ISceneActions.cs`
- `unity/Assets/Scripts/Core/Voice/ToolRouter.cs`: `ToolRouter`, `ToolReply`
- `voice/tools.json`
- `unity-tests/Voice/ToolRouterTests.cs` (with a fake `ISceneActions` that records calls)
- `unity-tests/UnityTests.csproj`: **only** to add `../voice/tools.json` as a copied `None` item (Link `voice/tools.json`)

## Reads (don't modify)
- `unity/Assets/Scripts/Scene/SceneController.cs`: the methods `ISceneActions` mirrors (it will implement the interface afterwards, outside this ticket)
- `unity/Assets/Scripts/Core/Scene/ViewState.cs`: the style of results
- PLAN.md → Phase 3 (tool table)
- AGENTS.md → Tickets (C# rules)

## Output (the contract)
```csharp
namespace OpenNeuro.Core.Voice {
  public interface ISceneActions {
    string Highlight(string region);
    string SetOpacity(string target, float alpha);   // alpha 0..1
    string Show(string target);
    string Hide(string target);
    string Isolate(string target);
    string Inflate(float amount);                    // 0..1
    string ResetView();
    string SceneState();                             // one or two sentences: what's visible, faded, highlighted
    string QuizStart(string scope);                  // scope may be null
    string QuizAnswer(string guess);
  }
  public sealed class ToolReply {
    public bool IsError;     // true: bad tool name or parameters (send back as an error result)
    public string Result;    // always set, speakable
  }
  public sealed class ToolRouter {
    public ToolRouter(ISceneActions scene);
    public static IReadOnlyList<string> ToolNames { get; }        // same order as voice/tools.json
    public ToolReply Handle(string toolName, string parametersJson);
  }
}
```

`voice/tools.json`: a JSON array, one object per tool: `{"name", "description", "parameters"}`, where `parameters` is a JSON Schema object (`type: object`, `properties`, `required`). The tools:

| name | parameters (required in **bold**) | calls |
|---|---|---|
| `highlight_region` | **`region`** string | `Highlight` |
| `set_opacity` | **`target`** string, **`alpha`** number | `SetOpacity` |
| `show` | **`target`** string | `Show` |
| `hide` | **`target`** string | `Hide` |
| `isolate` | **`target`** string | `Isolate` |
| `inflate` | **`amount`** number | `Inflate` |
| `reset_scene` | none | `ResetView` |
| `get_scene_state` | none | `SceneState` |
| `quiz_start` | `scope` string | `QuizStart` |
| `quiz_answer` | **`guess`** string | `QuizAnswer` |

Descriptions are written **for the LLM**: one or two sentences on when to call the tool and what the parameter accepts. For example, for `region`: *"A structure, group or lobe as the user said it, e.g. 'left hippocampus', 'ventricles', 'frontal lobe'. Pass the user's words; the scene resolves them."* `alpha`: *"0 = invisible, 1 = solid."* `target` also accepts `"all"`.

## Behaviour
1. Tool names match exactly (case-sensitive, as ElevenLabs sends them). An unknown name → `IsError`, `"Unknown tool <name>."`
2. `parametersJson` may be null, empty or `{}` for tools without required parameters. Invalid JSON, or a non-object → `IsError`, `"Bad parameters for <tool>."`
3. A missing or empty required string → `IsError`, `"<tool> needs <param>."`. Strings are trimmed.
4. **Numbers** are lenient, because LLMs vary: accept a JSON number or a numeric string (invariant culture). For `alpha` and `amount`, a value in (1, 100] is a percentage and is divided by 100. Then clamp to [0, 1]. Non-numeric → `IsError`, `"<tool> needs <param> as a number from 0 to 1."`
5. Unknown extra parameters are ignored.
6. An exception thrown by `ISceneActions` is caught → `IsError`, `"Something went wrong in the scene: <exception message>."` `Handle` itself never throws.
7. `ToolNames` lists exactly the table above, in order.

## Tests (must pass with `dotnet test unity-tests`)
- Each tool calls the right method with the right arguments (the fake records them), and `Result` is what the fake returned.
- `set_opacity` with `alpha` `0.3`, `"0.3"`, `30`, `"30"`, `150` (→ 1), `-1` (→ 0) and `"half"` (error).
- `quiz_start` with `{}`, `{"scope": ""}` (both → null scope) and `{"scope": "frontal lobe"}`.
- Missing `region` → error message `highlight_region needs region.` and the fake is not called.
- Unknown tool, null tool name, invalid JSON, `[]` as parameters → errors, no throw.
- A fake that throws → error reply, no throw.
- **Sync test:** parse `voice/tools.json`. Its names equal `ToolRouter.ToolNames` in order. Every entry has a non-empty description and a `parameters` object with `type: "object"`. Every name in `required` exists in `properties`. And for every required parameter, calling `Handle` without it gives the "needs" error, so the schema and the router can't disagree.

## Out of scope
- Any network, SDK or audio code (the Unity adapter is written after the SDK is confirmed)
- Making `SceneController` implement `ISceneActions`, and `Inflate` / `SceneState` / quiz behaviour in the scene
- Electrode planning tools (Phase 5)

## Done when
- `dotnet test unity-tests` passes, with the output in the PR
- `voice/tools.json` is valid JSON and reads well as instructions to an LLM (the reviewer reads it)
