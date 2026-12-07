# 006: Trajectory evaluator in C# (matches the Python reference)

Status: done (PR #8)
Needs first: 001 (creates `unity-tests/`), 005 (fixtures + `expected.json`)

## Goal
Unity evaluates electrode paths live while you drag the entry point, with **exactly** the same answers as `trajectory.py`. That is proven by reproducing ticket 005's `expected.json`, so axis, rounding and frame bugs can't hide between the two languages.

## Owns (create or modify only these)
- `unity/Assets/Scripts/Core/Planning/VolumeData.cs`: loads `volume.json` + the two `.bin` files
- `unity/Assets/Scripts/Core/Planning/Trajectory.cs`: `Trajectory.Evaluate`, `TrajectoryResult`, `RegionRun`
- `unity-tests/Planning/TrajectoryTests.cs`
- `unity-tests/UnityTests.csproj`: only to add fixture copying (`tests/fixtures/trajectories/**` → output dir) if needed

## Reads (don't modify)
- `tickets/004-volume-export.md` (file layout) and `tickets/005-trajectory-reference.md` (rules 1–7; follow them exactly)
- `tests/fixtures/trajectories/` (volume, `cases.json`, `expected.json`)
- `trajectory.py`: the reference, when the ticket text is unclear

## Output (the contract)
```csharp
namespace OpenNeuro.Core.Planning {
  public sealed class VolumeData {
    public static VolumeData Load(string folder);        // reads volume.json, labels.bin, ventricle_dist.bin
    public int[] Shape;                                  // nx, ny, nz
    public double[,] VoxelToGltf;                        // 4x4
    public double[,] GltfToVoxel;                        // its inverse, computed once at load
    public IReadOnlyDictionary<int, string> Labels;
    public ISet<int> VentricleLabels;
    public ushort LabelAt(int i, int j, int k);          // index i + nx*(j + ny*k)
    public double DistanceMmAt(int i, int j, int k);     // raw * DistanceScaleMm
  }
  public sealed class RegionRun { public string Name; public int Label; public double FromMm; public double ToMm; }
  public sealed class TrajectoryResult {
    public double[] EntryM, TargetM; public double MarginMm, StepMm, LengthMm; public int Samples;
    public string TargetLabel;                         // null when label 0
    public List<RegionRun> Regions;
    public double? MinVentricleMm, MinVentricleAtMm;
    public List<string> Flags;
    public string ToJson();                            // same field names as trajectory.py (snake_case), same rounding
  }
  public static class Trajectory {
    public static TrajectoryResult Evaluate(VolumeData v, double[] entryM, double[] targetM,
                                            double marginMm = 3.0, double stepMm = 0.5);
  }
}
```
Inputs are in the **glTF scene frame** (like `manifest.json`), not Unity world space. The Unity glue that converts a world-space point to this frame (inverse of the Brain parent's transform, then negate X) isn't part of this ticket.

## Behaviour
Implement rules 1–7 of ticket 005 literally:
- double precision throughout
- `Math.Floor(v + 0.5)` for nearest voxel (**not** `Math.Round`, which is banker's)
- `Math.Ceiling` for the sample count
- rounding at output only, with `Math.Round(x, n, MidpointRounding.AwayFromZero)`, matching Python's output for the fixture values (check by test)

Read the `.bin` files as little-endian regardless of platform.

## Tests (`unity-tests/Planning/TrajectoryTests.cs`)
- Load the fixture volume. `Shape`, the label count and `VentricleLabels` match `volume.json`. `GltfToVoxel · VoxelToGltf ≈ I` within 1e-12.
- For every case in `cases.json`, `Evaluate(...)` produces the same:
  - sample count
  - region names, labels and depths
  - `min_ventricle_mm` and its depth
  - flags in the same order

  as `expected.json`, comparing the rounded values exactly.
- `ToJson()` parsed back equals the corresponding `expected.json` object (Newtonsoft `JToken.DeepEquals`).
- Timing sanity: 1,000 evaluations of a 100 mm path on the fixture take < 1 s on the test machine. Fast enough for per-frame dragging.

## Out of scope
MonoBehaviours, line rendering, colliders, world↔scene conversion, async loading, the head surface.

## Done when
- `dotnet test unity-tests` and `python -m pytest -q tests` both pass.
- Reviewer: in Unity, the glue logs the same region list for one path as `python trajectory.py ... --json`.
