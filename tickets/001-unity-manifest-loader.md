# 001: Unity manifest loader and name resolver (pure C#)

Status: done (PR #2)
Needs first: none

## Goal
Unity can read a brain `manifest.json` into typed structures, and can turn a spoken phrase ("left hippocampus", "superior frontal", "frontal lobe", "ventricles") into the structures it means. The voice agent's tools (`highlight_region`, `set_opacity`, `isolate`, quiz) all resolve names through this one function. This ticket also creates `unity-tests/`, the plain `dotnet test` project that later C# tickets add to.

## Owns (create or modify only these)
- `unity/Assets/Scripts/Core/Brain/Manifest.cs`: `StructureInfo`, `Manifest.Parse`
- `unity/Assets/Scripts/Core/Brain/NameResolver.cs`: `NameResolver`, `ResolveResult`, `MatchKind`, the lobe table
- `unity-tests/UnityTests.csproj`, `unity-tests/Brain/ManifestTests.cs`, `unity-tests/Brain/NameResolverTests.cs`
- `unity-tests/fixtures/manifest_sub-01_brain.json` (a copy of `meshes/sub-01_brain/manifest.json`)
- `unity-tests/.gitignore` (`bin/`, `obj/`)

The `unity/` Unity project doesn't exist yet. Create only the `Core/` folders above. Don't create a Unity project, `.meta` files, asmdefs or MonoBehaviours. The MonoBehaviour that attaches these to GameObjects is written in the editor later.

## Reads (don't modify)
- `meshes/sub-01_brain/manifest.json`: real data (97 entries: 64 cortex patches, 16 subcortical, 8 ventricle, 4 cerebellum, 3 white_matter, 1 brainstem, 1 csf)
- `labels.py` (`group`, `hemisphere`): how groups and hemispheres are assigned
- AGENTS.md → Conventions (manifest fields) and Tickets (C# rules)

## Input
`manifest.json`: a JSON array. Every entry has `label` (int), `name`, `group` (string or null), `hemisphere` ("left"/"right"/null), `color` ([r,g,b,a] 0–255), `triangles`, `centroid_m` ([x,y,z], glTF frame). Volume meshes also have `voxels`, `volume_ml`. Cortex patches also have `area_cm2`, `source`. Later entries may add `morph_targets` (string array, ticket 002). Ignore unknown fields.

## Output (the contract)
```csharp
namespace OpenNeuro.Core.Brain {
  public sealed class StructureInfo {
    public string Name;            // "Left-Hippocampus", "ctx-lh-superiorfrontal" (matches the GLB file name)
    public int Label;
    public string Group;           // null allowed
    public string Hemisphere;      // "left" | "right" | null
    public byte[] Color;           // length 4, RGBA
    public double? VolumeMl;
    public double? AreaCm2;
    public double[] CentroidM;     // length 3, glTF frame (NOT Unity: Unity negates X)
    public int Triangles;
    public string[] MorphTargets;  // empty array when absent, never null
  }
  public static class Manifest {
    public static IReadOnlyList<StructureInfo> Parse(string json);   // throws FormatException with the entry index on bad data
  }
  public enum MatchKind { None, Exact, Name, Group, Lobe, Prefix, Fuzzy }
  public sealed class ResolveResult {
    public MatchKind Kind;
    public IReadOnlyList<StructureInfo> Matches;   // empty for None; for Fuzzy, up to 5 suggestions, best first
    public string Description;                     // short, speakable: "Left-Hippocampus", "both superior frontal patches", "20 frontal lobe patches"
  }
  public sealed class NameResolver {
    public NameResolver(IReadOnlyList<StructureInfo> structures);
    public ResolveResult Resolve(string spoken);
  }
}
```
JSON parsing uses Newtonsoft.Json (NuGet in the test project; the Unity project will add `com.unity.nuget.newtonsoft-json`).

## Behaviour (resolver, apply in order; the first rule that matches wins)
1. **Exact:** case-insensitive equality with a `Name` → that one structure.
2. **Normalise** the phrase: lowercase; `-` and `_` → space; drop the stop words `the my me show of a an gyrus lobe region area please`. Exception: keep `area` when the phrase would otherwise be empty. Pull out a hemisphere word if present (`left`/`l`/`lh` → left, `right`/`r`/`rh` → right) and use it as a filter. The **core** is the remaining words joined with no spaces ("superior frontal" → `superiorfrontal`). A structure's core is its name with the `Left-`/`Right-`/`ctx-lh-`/`ctx-rh-` prefix removed, lowercased, without `-`/`_`.
3. **Name:** structures whose core equals the query core (after the hemisphere filter). "hippocampus" → both hippocampi. "left superior frontal" → `ctx-lh-superiorfrontal`. "brain stem" → `Brain-Stem`.
4. **Group:** the core (also tried without a trailing `s`) equals a group name with `_` removed: `cortex`, `subcortical`, `ventricle`, `whitematter`, `cerebellum`, `brainstem`, `csf`. "ventricles" → all 8. "left cortex" → 32 left patches.
5. **Lobe:** the core is a lobe in the table below → the cortex patches of those DKT regions (both hemispheres unless filtered). "frontal lobe" → 20 patches.
6. **Prefix:** the query core has ≥ 5 characters and is a prefix of a structure core: "accumbens" → `*-Accumbens-area`.
7. **Fuzzy:** Levenshtein distance between the cores ≤ max(1, core length / 5) → up to 5 suggestions sorted by distance, then name. "hipocampus" → both hippocampi.
8. Otherwise **None** with no matches. Nothing throws on user input.

Lobe table (DKT regions, as in the cortex patch names):
| Lobe | Regions |
|---|---|
| frontal | superiorfrontal, rostralmiddlefrontal, caudalmiddlefrontal, parsopercularis, parstriangularis, parsorbitalis, lateralorbitofrontal, medialorbitofrontal, precentral, paracentral |
| parietal | superiorparietal, inferiorparietal, supramarginal, postcentral, precuneus |
| temporal | superiortemporal, middletemporal, inferiortemporal, transversetemporal, entorhinal, parahippocampal, fusiform |
| occipital | lateraloccipital, lingual, cuneus, pericalcarine |
| cingulate | rostralanteriorcingulate, caudalanteriorcingulate, posteriorcingulate, isthmuscingulate |
| insula | insula |

`medialwall` belongs to no lobe.

## Tests
Parse (using the fixture):
- 97 entries. `Left-Hippocampus` has `VolumeMl` set, `AreaCm2` null, `Group == "subcortical"`, `Hemisphere == "left"`, 4 colour bytes. `ctx-lh-medialwall` has `AreaCm2` set and `VolumeMl` null. `MorphTargets` is empty, not null.
- A manifest entry with `"morph_targets": ["inflated"]` parses it. Unknown extra fields are ignored. A missing `name` throws `FormatException` mentioning the index.

Resolve:
| Phrase | Kind | Matches |
|---|---|---|
| `Left-Hippocampus` | Exact | Left-Hippocampus |
| `left hippocampus` | Name | Left-Hippocampus |
| `the hippocampus` | Name | Left-, Right-Hippocampus |
| `superior frontal gyrus` | Name | ctx-lh-, ctx-rh-superiorfrontal |
| `right superior frontal` | Name | ctx-rh-superiorfrontal |
| `brain stem` | Name | Brain-Stem |
| `ventricles` | Group | 8 ventricle entries |
| `left cortex` | Group | 32 `ctx-lh-*` |
| `frontal lobe` | Lobe | 20 patches |
| `left temporal lobe` | Lobe | 7 patches |
| `accumbens` | Prefix | Left-, Right-Accumbens-area |
| `hipocampus` | Fuzzy | both hippocampi first |
| `banana` | None | empty |

Each lobe's region list must match the cortex patches actually present in the fixture: 31 regions × 2 hemispheres, plus 2 medial walls.

## Out of scope
MonoBehaviours, GameObjects, materials, GLB loading, synonyms beyond the rules above (e.g. "seahorse"), anything that needs `UnityEngine`.

## Done when
- `dotnet test unity-tests` passes on Linux with the .NET 8 SDK. The csproj uses `LangVersion 9.0`, `ImplicitUsings disable`, `Nullable disable`, and compiles `../unity/Assets/Scripts/Core/**/*.cs`.
- `python -m pytest -q tests` still passes (untouched).
- Reviewer reads `Description` strings for the table above aloud: they should sound fine spoken.
