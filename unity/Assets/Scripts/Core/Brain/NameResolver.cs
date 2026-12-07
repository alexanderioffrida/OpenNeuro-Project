using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;

namespace OpenNeuro.Core.Brain
{
    public enum MatchKind { None, Exact, Name, Group, Lobe, Prefix, Fuzzy }

    public sealed class ResolveResult
    {
        public MatchKind Kind;
        public IReadOnlyList<StructureInfo> Matches;   // empty for None; for Fuzzy, up to 5 suggestions, best first
        public string Description;                     // short, speakable
    }

    /// <summary>Turns a spoken phrase ("left hippocampus", "frontal lobe", "ventricles") into manifest structures.
    /// Rules, first match wins: Exact, Name, Group, Lobe, Prefix, Fuzzy, else None.</summary>
    public sealed class NameResolver
    {
        public const int MaxSuggestions = 5;

        /// <summary>DKT cortex regions per lobe, as they appear in the cortex patch names. medialwall is in none.</summary>
        public static readonly IReadOnlyDictionary<string, string[]> Lobes = new Dictionary<string, string[]>
        {
            { "frontal", new[] { "superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal", "parsopercularis",
                                 "parstriangularis", "parsorbitalis", "lateralorbitofrontal", "medialorbitofrontal",
                                 "precentral", "paracentral" } },
            { "parietal", new[] { "superiorparietal", "inferiorparietal", "supramarginal", "postcentral", "precuneus" } },
            { "temporal", new[] { "superiortemporal", "middletemporal", "inferiortemporal", "transversetemporal",
                                  "entorhinal", "parahippocampal", "fusiform" } },
            { "occipital", new[] { "lateraloccipital", "lingual", "cuneus", "pericalcarine" } },
            { "cingulate", new[] { "rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate",
                                   "isthmuscingulate" } },
            { "insula", new[] { "insula" } },
        };

        static readonly HashSet<string> StopWords = new HashSet<string>
            { "the", "my", "me", "show", "of", "a", "an", "gyrus", "lobe", "region", "area", "please" };

        static readonly string[] Groups =
            { "cortex", "subcortical", "ventricle", "white_matter", "cerebellum", "brainstem", "csf" };

        // Spoken forms of the DKT region names, for descriptions only.
        static readonly Dictionary<string, string> RegionWords = new Dictionary<string, string>
        {
            { "superiorfrontal", "superior frontal" }, { "rostralmiddlefrontal", "rostral middle frontal" },
            { "caudalmiddlefrontal", "caudal middle frontal" }, { "parsopercularis", "pars opercularis" },
            { "parstriangularis", "pars triangularis" }, { "parsorbitalis", "pars orbitalis" },
            { "lateralorbitofrontal", "lateral orbitofrontal" }, { "medialorbitofrontal", "medial orbitofrontal" },
            { "superiorparietal", "superior parietal" }, { "inferiorparietal", "inferior parietal" },
            { "superiortemporal", "superior temporal" }, { "middletemporal", "middle temporal" },
            { "inferiortemporal", "inferior temporal" }, { "transversetemporal", "transverse temporal" },
            { "lateraloccipital", "lateral occipital" }, { "rostralanteriorcingulate", "rostral anterior cingulate" },
            { "caudalanteriorcingulate", "caudal anterior cingulate" }, { "posteriorcingulate", "posterior cingulate" },
            { "isthmuscingulate", "isthmus cingulate" }, { "medialwall", "medial wall" },
        };

        static readonly Dictionary<string, string[]> GroupNouns = new Dictionary<string, string[]>
        {
            { "cortex", new[] { "cortex patch", "cortex patches" } },
            { "subcortical", new[] { "subcortical structure", "subcortical structures" } },
            { "ventricle", new[] { "ventricle structure", "ventricle structures" } },
            { "white_matter", new[] { "white matter structure", "white matter structures" } },
            { "cerebellum", new[] { "cerebellum structure", "cerebellum structures" } },
            { "brainstem", new[] { "brainstem structure", "brainstem structures" } },
            { "csf", new[] { "CSF region", "CSF regions" } },
        };

        readonly List<StructureInfo> structures;
        readonly Dictionary<StructureInfo, string> cores = new Dictionary<StructureInfo, string>();

        public NameResolver(IReadOnlyList<StructureInfo> structures)
        {
            if (structures == null) throw new ArgumentNullException(nameof(structures));
            this.structures = structures.Where(s => s != null && s.Name != null).ToList();
            foreach (var s in this.structures) cores[s] = StructureCore(s.Name);
        }

        public ResolveResult Resolve(string spoken)
        {
            var phrase = (spoken ?? "").Trim();
            if (phrase.Length == 0) return None(phrase);

            // 1. Exact
            var exact = structures.FirstOrDefault(s => string.Equals(s.Name, phrase, StringComparison.OrdinalIgnoreCase));
            if (exact != null) return Result(MatchKind.Exact, new List<StructureInfo> { exact }, Display(exact));

            // 2. Normalise
            string hemisphere;
            var core = QueryCore(phrase, out hemisphere);
            if (core.Length == 0) return None(phrase);
            var pool = structures.Where(s => hemisphere == null || s.Hemisphere == hemisphere).ToList();
            var side = hemisphere == null ? "" : hemisphere + " ";

            // 3. Name
            var named = pool.Where(s => cores[s] == core).ToList();
            if (named.Count > 0) return Result(MatchKind.Name, named, Describe(named));

            // 4. Group
            foreach (var candidate in core.EndsWith("s") ? new[] { core, core.Substring(0, core.Length - 1) } : new[] { core })
            {
                var group = Groups.FirstOrDefault(g => g.Replace("_", "") == candidate);
                if (group == null) continue;
                var members = pool.Where(s => s.Group == group).ToList();
                if (members.Count == 0) continue;
                var nouns = GroupNouns[group];
                var text = members.Count == 1 ? Display(members[0]) : members.Count + " " + side + nouns[1];
                return Result(MatchKind.Group, members, text);
            }

            // 5. Lobe
            string[] regions;
            if (Lobes.TryGetValue(core, out regions))
            {
                var patches = pool.Where(s => s.Group == "cortex" && regions.Contains(cores[s])).ToList();
                if (patches.Count > 0)
                {
                    var lobe = core == "cingulate" || core == "insula" ? core : core + " lobe";
                    var text = patches.Count == 1 ? Display(patches[0])
                        : patches.Count + " " + side + lobe + " patches";
                    return Result(MatchKind.Lobe, patches, text);
                }
            }

            // 6. Prefix
            if (core.Length >= 5)
            {
                var prefixed = pool.Where(s => cores[s].StartsWith(core, StringComparison.Ordinal)).ToList();
                if (prefixed.Count > 0) return Result(MatchKind.Prefix, prefixed, Describe(prefixed));
            }

            // 7. Fuzzy
            int limit = Math.Max(1, core.Length / 5);
            var suggestions = pool
                .Select(s => new { s, d = Levenshtein(core, cores[s]) })
                .Where(x => x.d <= limit)
                .OrderBy(x => x.d).ThenBy(x => x.s.Name, StringComparer.Ordinal)
                .Take(MaxSuggestions)
                .Select(x => x.s)
                .ToList();
            if (suggestions.Count > 0)
                return Result(MatchKind.Fuzzy, suggestions, "did you mean " + JoinOr(suggestions.Select(Display).ToList()) + "?");

            // 8. None
            return None(phrase);
        }

        static ResolveResult Result(MatchKind kind, List<StructureInfo> matches, string description)
        {
            return new ResolveResult { Kind = kind, Matches = matches.AsReadOnly(), Description = description };
        }

        static ResolveResult None(string phrase)
        {
            var text = phrase.Length == 0 ? "no structure name given" : "no structure matches " + phrase;
            return Result(MatchKind.None, new List<StructureInfo>(), text);
        }

        static string QueryCore(string phrase, out string hemisphere)
        {
            var cleaned = new StringBuilder(phrase.Length);
            foreach (var ch in phrase.ToLowerInvariant())
                cleaned.Append(char.IsLetterOrDigit(ch) ? ch : ' ');   // '-' and '_' (and stray punctuation) -> space
            var words = cleaned.ToString().Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);

            bool left = false, right = false, hadArea = false;
            var kept = new List<string>();
            foreach (var w in words)
            {
                if (w == "left" || w == "l" || w == "lh") left = true;
                else if (w == "right" || w == "r" || w == "rh") right = true;
                else if (StopWords.Contains(w)) hadArea |= w == "area";
                else kept.Add(w);
            }
            if (left && right) kept.RemoveAll(w => w == "and" || w == "both");   // "left and right hippocampus"
            if (kept.Count == 0 && hadArea) kept.Add("area");
            hemisphere = left == right ? null : left ? "left" : "right";
            return string.Concat(kept);
        }

        static string StructureCore(string name)
        {
            var core = StripPrefix(name);
            return core.ToLowerInvariant().Replace("-", "").Replace("_", "");
        }

        static string StripPrefix(string name)
        {
            foreach (var prefix in new[] { "ctx-lh-", "ctx-rh-", "Left-", "Right-" })
                if (name.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) return name.Substring(prefix.Length);
            return name;
        }

        static bool IsCortexPatch(StructureInfo s)
        {
            return s.Name.StartsWith("ctx-lh-", StringComparison.OrdinalIgnoreCase)
                || s.Name.StartsWith("ctx-rh-", StringComparison.OrdinalIgnoreCase);
        }

        static string RegionSpoken(StructureInfo s)
        {
            var core = StructureCore(s.Name);
            string words;
            return RegionWords.TryGetValue(core, out words) ? words : core;
        }

        /// <summary>One structure, as it should be spoken: the name, or "left superior frontal" for a cortex patch.</summary>
        static string Display(StructureInfo s)
        {
            if (!IsCortexPatch(s)) return s.Name;
            var side = s.Name.StartsWith("ctx-lh-", StringComparison.OrdinalIgnoreCase) ? "left " : "right ";
            return side + RegionSpoken(s);
        }

        static string Describe(List<StructureInfo> matches)
        {
            if (matches.Count == 1) return Display(matches[0]);
            if (matches.Count == 2 && StructureCore(matches[0].Name) == StructureCore(matches[1].Name)
                && matches.Any(s => s.Hemisphere == "left") && matches.Any(s => s.Hemisphere == "right"))
            {
                if (IsCortexPatch(matches[0])) return "both " + RegionSpoken(matches[0]) + " patches";
                return "left and right " + StripPrefix(matches[0].Name).Replace('-', ' ').Replace('_', ' ').ToLowerInvariant();
            }
            if (matches.Count <= 3) return JoinAnd(matches.Select(Display).ToList());
            return matches.Count + " structures";
        }

        static string JoinAnd(List<string> items) { return Join(items, " and "); }

        static string JoinOr(List<string> items) { return Join(items, " or "); }

        static string Join(List<string> items, string last)
        {
            if (items.Count == 1) return items[0];
            return string.Join(", ", items.Take(items.Count - 1)) + last + items[items.Count - 1];
        }

        static int Levenshtein(string a, string b)
        {
            var previous = new int[b.Length + 1];
            var current = new int[b.Length + 1];
            for (int j = 0; j <= b.Length; j++) previous[j] = j;
            for (int i = 1; i <= a.Length; i++)
            {
                current[0] = i;
                for (int j = 1; j <= b.Length; j++)
                {
                    int cost = a[i - 1] == b[j - 1] ? 0 : 1;
                    current[j] = Math.Min(Math.Min(current[j - 1] + 1, previous[j] + 1), previous[j - 1] + cost);
                }
                var swap = previous; previous = current; current = swap;
            }
            return previous[b.Length];
        }
    }
}
