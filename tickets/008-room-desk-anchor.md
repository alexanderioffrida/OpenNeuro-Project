# 008: Room report reader and desk anchor (pure C#)

Status: done (PR #10)
Needs first: none

## Goal
Unity can read the room scan's `room.json` (written by `video_to_scan.py` via `room_geometry.room_frame`, ticket 007) and get the desk-top pose in **Unity's frame**, so `BrainPlacer` can put the brain on the scanned desk instead of the placeholder cube. It also gives speakable warnings when the scan's scale looks wrong (the first real scan put a conference table at 0.625 m, where 0.74 m is typical).

## Owns (create or modify only these)
- `unity/Assets/Scripts/Core/Room/RoomInfo.cs`: `RoomInfo`, `DeskInfo`, `RoomInfo.Parse`
- `unity/Assets/Scripts/Core/Room/DeskAnchor.cs`: `DeskAnchor`, `RoomFrame`
- `unity-tests/Room/RoomInfoTests.cs`, `unity-tests/Room/DeskAnchorTests.cs`
- `unity-tests/fixtures/room/` (hand-written `room.json` variants, see Tests)

## Reads (don't modify)
- `room_geometry.py`: what `room_frame` returns, especially `desk.yaw_deg` (about +Y, of the desk's long side from +X, in [0, 180))
- `video_to_scan.py` → `write_outputs`: the extra keys it adds to `room.json` (`source`, `frames`, `warnings`, `vggt`, ...)
- `tickets/007-room-geometry.md`: the `room.json` contract
- `meshes/room/room.json`: a real example (don't copy it into fixtures; write small ones by hand)
- AGENTS.md → Tickets (C# rules) and Conventions (axes)

## Input
`room.json`, a JSON object in **glTF axes, metres, floor at y = 0**. Fields used:
```json
{
  "ceiling_m": 2.61, "ceiling_found": true, "scaled_from": "ceiling",
  "desk": {"height_m": 0.74, "center_m": [0.8, 0.74, -1.2], "size_m": [1.4, 0.7], "yaw_deg": 12.0, "area_m2": 0.95},
  "check": {"desk_height_m": 0.74, "ceiling_height_m": 2.61},
  "size_m": [4.0, 2.6, 3.0],
  "warnings": []
}
```
`desk` may be `null`. `ceiling_m` may be `null`. `check` may have either key or neither. `warnings` and `size_m` may be missing. Ignore every other key.

## Output (the contract)
```csharp
namespace OpenNeuro.Core.Room {
  public sealed class DeskInfo {
    public double HeightM;
    public double[] CenterM;      // length 3, glTF frame
    public double[] SizeM;        // length 2, long side first
    public double YawDeg;         // glTF frame, [0, 180)
    public double AreaM2;
  }
  public sealed class RoomInfo {
    public double? CeilingM;
    public bool CeilingFound;
    public string ScaledFrom;     // "ceiling" | "desk"
    public DeskInfo Desk;         // null when no desk was found
    public double? CheckDeskHeightM;
    public double? CheckCeilingHeightM;
    public double[] SizeM;        // length 3 or null
    public string[] Warnings;     // never null
    public static RoomInfo Parse(string json);   // FormatException on bad data, naming the field
  }
  public sealed class DeskAnchor {
    public double[] PositionUnity;   // length 3: desk-top centre, Unity frame (glTF with X negated)
    public double YawUnityDeg;       // [0, 180): Unity rotation about +Y that turns +X onto the desk's long side
    public double[] SizeM;           // copied from DeskInfo
  }
  public static class RoomFrame {
    public static double[] GltfToUnity(double[] p);              // (x, y, z) -> (-x, y, z); new array
    public static double YawGltfToUnity(double yawDeg);          // see Behaviour 3
    public static DeskAnchor Anchor(RoomInfo room);              // null when room.Desk is null
    public static IReadOnlyList<string> ScaleWarnings(RoomInfo room, double typicalDeskM = 0.74, double tolerance = 0.06);
  }
}
```

## Behaviour
1. `Parse` uses Newtonsoft.Json and accepts integers where doubles are expected. A missing or non-numeric `desk.center_m` / `desk.size_m` / `desk.height_m` → `FormatException("room.json: desk.center_m ...")`. A missing `desk` key counts as null.
2. `GltfToUnity` negates X only. Unity's glTFast import does the same, so the room mesh and the anchor agree.
3. **Yaw:** glTF yaw `y` rotates +X to `(cos y, 0, −sin y)` (right-handed, about +Y). In Unity that direction becomes `(−cos y, 0, −sin y)`. Unity's `Quaternion.Euler(0, θ, 0)` turns +X to `(cos θ, 0, −sin θ)`, so `θ = 180 − y`, reduced to [0, 180) because a rectangle's long side has no direction. Examples: 0 → 0, 30 → 150, 90 → 90, 179 → 1. Write the derivation in a comment.
4. `Anchor`: `PositionUnity = GltfToUnity(Desk.CenterM)`, with Y set to `Desk.HeightM` (the desk-top height, not the patch centroid's height if they differ).
5. `ScaleWarnings` returns speakable sentences (empty when nothing is wrong):
   - if `ScaledFrom == "ceiling"` and there is a desk height (`CheckDeskHeightM`, else `Desk.HeightM`) outside `typicalDeskM ± tolerance`: `"The desk comes out at 0.63 m; desks are usually about 0.74 m, so the scale may be off by 18%. Measure the desk and re-fuse with --desk."` The percentage is `|typical / measured − 1|`, rounded to a whole number.
   - if `ScaledFrom == "desk"` and `CheckCeilingHeightM` is below 2.1 or above 4.0: `"The ceiling comes out at X m, which is unusual; check the desk height you gave."`
   - each entry of `Warnings` (from `video_to_scan.py`) is passed through unchanged, after the above.
   - numbers are formatted with `CultureInfo.InvariantCulture`, 2 decimals for metres.
6. Nothing here throws on a well-formed file with `desk: null`. `Anchor` returns null.

## Tests (must pass with `dotnet test unity-tests`)
Fixtures (hand-written):
- `room_ok.json`: the Input example above
- `room_no_desk.json`: `desk: null`, `ceiling_found: false`, `scaled_from: "desk"`, no `check`
- `room_low_desk.json`: `scaled_from: "ceiling"`, desk height 0.6253, `check.desk_height_m` 0.6253, `warnings: ["scan warning from python"]`
- `room_bad.json`: `desk.center_m` is `[1, 2]`

Cases:
- Parse `room_ok.json`: every field as written. Unknown keys (add `"vggt": {...}` to the fixture) are ignored.
- `room_no_desk.json`: `Desk` null, `CeilingM` null, `Warnings` empty array, `Anchor` returns null.
- `room_bad.json` → `FormatException` whose message contains `desk.center_m`.
- `GltfToUnity([0.8, 0.74, −1.2])` = `[−0.8, 0.74, −1.2]` and doesn't modify its input.
- Yaw table: 0→0, 12→168, 30→150, 90→90, 179→1, 179.999→~0.001, and the result is always in [0, 180).
- Yaw by vectors: for 20 yaws, rotating Unity +X by the result equals the negated-X glTF long-side direction, up to sign (the rectangle is symmetric).
- `Anchor(room_ok)`: position `[−0.8, 0.74, −1.2]`, yaw 168, size `[1.4, 0.7]`.
- `ScaleWarnings(room_low_desk)`: 2 entries. The first contains `0.63 m` and `18%` (0.74 / 0.6253 − 1 = 0.183). The second is `scan warning from python`.
- `ScaleWarnings(room_ok)`: empty.

## Out of scope
- MonoBehaviours, and changing `BrainPlacer` to use this (done in the editor afterwards)
- Loading `room.glb`
- Changing `room_geometry.py` or `video_to_scan.py`

## Done when
- `dotnet test unity-tests` passes, with the test output in the PR
- Core has no `UnityEngine` references, and the yaw derivation comment is there
