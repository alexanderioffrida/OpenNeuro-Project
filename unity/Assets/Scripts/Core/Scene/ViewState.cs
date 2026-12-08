using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using OpenNeuro.Core.Brain;

namespace OpenNeuro.Core.Scene
{
    /// <summary>What one structure should look like. The Unity side copies this onto renderers.</summary>
    public sealed class PartState
    {
        public bool Visible = true;
        public float Alpha = 1f;          // 0..1
        public bool Highlighted;
    }

    /// <summary>What a scene action did, as a short sentence the voice agent can say.</summary>
    public sealed class ActionResult
    {
        public bool Ok;
        public string Message;
        public IReadOnlyList<StructureInfo> Targets;   // never null; what the camera should frame (empty: keep it)
    }

    /// <summary>
    /// The brain's display state, with no Unity in it: visibility, opacity and the current highlight for every
    /// structure, changed by the same actions the keyboard panel and the voice agent's tools call.
    /// Targets are spoken phrases resolved by <see cref="NameResolver"/>, plus "all".
    /// </summary>
    public sealed class ViewState
    {
        public const string All = "all";

        /// <summary>Alpha that occluders drop to when a deep structure is highlighted.</summary>
        public float FadeAlpha = 0.15f;

        /// <summary>Groups that hide deep structures. Highlighting anything outside them fades these.</summary>
        public string[] OccluderGroups = { "cortex", "white_matter", "csf" };

        readonly IReadOnlyList<StructureInfo> structures;
        readonly NameResolver resolver;
        readonly Dictionary<string, PartState> parts = new Dictionary<string, PartState>(StringComparer.Ordinal);

        /// <summary>Goes up by one on every change, so the Unity side applies the state only when it moved.</summary>
        public int Version { get; private set; }

        public IReadOnlyList<StructureInfo> Selection { get; private set; } = new StructureInfo[0];

        public ViewState(IReadOnlyList<StructureInfo> structures)
        {
            this.structures = structures ?? throw new ArgumentNullException(nameof(structures));
            resolver = new NameResolver(structures);
            foreach (var s in structures) parts[s.Name] = new PartState();
        }

        public IReadOnlyList<StructureInfo> Structures => structures;

        public PartState this[string name] => parts[name];

        /// <summary>Make the target stand out: shown, fully opaque, flagged as highlighted, and (when it is
        /// a deep structure) the occluder groups faded to <see cref="FadeAlpha"/>. Clears the previous
        /// highlight and its fading.</summary>
        public ActionResult Highlight(string target)
        {
            var found = Resolve(target, out var fail);
            if (found == null) return fail;
            ClearHighlight();
            var targetNames = new HashSet<string>(found.Select(s => s.Name));
            bool deep = found.Any(s => !IsOccluder(s));
            foreach (var s in structures)
            {
                var p = parts[s.Name];
                if (targetNames.Contains(s.Name))
                {
                    p.Visible = true;
                    p.Alpha = 1f;
                    p.Highlighted = true;
                }
                else if (deep && IsOccluder(s) && p.Visible)
                {
                    p.Alpha = Math.Min(p.Alpha, FadeAlpha);
                }
            }
            Selection = found;
            return Changed(found, Describe(found));
        }

        /// <summary>Set the opacity of the target (alpha is clamped to 0..1).</summary>
        public ActionResult SetOpacity(string target, float alpha)
        {
            var found = Resolve(target, out var fail);
            if (found == null) return fail;
            float a = Clamp01(alpha);
            foreach (var s in found) parts[s.Name].Alpha = a;
            return Changed(new StructureInfo[0],
                $"{Label(target, found)} opacity {Math.Round(a * 100).ToString(CultureInfo.InvariantCulture)}%");
        }

        public ActionResult Show(string target) { return SetVisible(target, true); }

        public ActionResult Hide(string target) { return SetVisible(target, false); }

        /// <summary>Show only the target, at full opacity; everything else is hidden.</summary>
        public ActionResult Isolate(string target)
        {
            var found = Resolve(target, out var fail);
            if (found == null) return fail;
            var keep = new HashSet<string>(found.Select(s => s.Name));
            foreach (var s in structures)
            {
                var p = parts[s.Name];
                p.Visible = keep.Contains(s.Name);
                if (p.Visible) p.Alpha = 1f;
            }
            return Changed(found, $"Showing only {Label(target, found)}");
        }

        /// <summary>Everything visible and opaque, nothing highlighted.</summary>
        public ActionResult Reset()
        {
            foreach (var p in parts.Values)
            {
                p.Visible = true;
                p.Alpha = 1f;
                p.Highlighted = false;
            }
            Selection = new StructureInfo[0];
            return Changed(structures, "Showing the whole brain");
        }

        ActionResult SetVisible(string target, bool visible)
        {
            var found = Resolve(target, out var fail);
            if (found == null) return fail;
            foreach (var s in found) parts[s.Name].Visible = visible;
            return Changed(new StructureInfo[0], $"{(visible ? "Showing" : "Hid")} {Label(target, found)}");
        }

        void ClearHighlight()
        {
            if (Selection.Count == 0) return;
            foreach (var s in structures)
            {
                var p = parts[s.Name];
                p.Highlighted = false;
                if (IsOccluder(s) && p.Alpha <= FadeAlpha) p.Alpha = 1f;
            }
            Selection = new StructureInfo[0];
        }

        bool IsOccluder(StructureInfo s)
        {
            return s.Group != null && Array.IndexOf(OccluderGroups, s.Group) >= 0;
        }

        /// <summary>The structures a phrase means, or null with a speakable failure in `fail`.</summary>
        IReadOnlyList<StructureInfo> Resolve(string target, out ActionResult fail)
        {
            fail = null;
            if (string.Equals((target ?? "").Trim(), All, StringComparison.OrdinalIgnoreCase)) return structures;
            var r = resolver.Resolve(target ?? "");
            if (r.Kind == MatchKind.None)
            {
                fail = Failed($"I couldn't find \"{target}\".");
                return null;
            }
            if (r.Kind == MatchKind.Fuzzy)
            {
                fail = Failed($"No exact match for \"{target}\". Did you mean {string.Join(", ", r.Matches.Select(m => m.Name))}?");
                return null;
            }
            return r.Matches;
        }

        static string Label(string target, IReadOnlyList<StructureInfo> found)
        {
            if (found.Count == 1) return found[0].Name;
            return $"{(target ?? "").Trim()} ({found.Count} structures)";
        }

        /// <summary>"Left-Hippocampus: subcortical, left, 4.1 ml" or "hippocampus: 2 structures, 8.3 ml".</summary>
        public static string Describe(IReadOnlyList<StructureInfo> found)
        {
            if (found.Count == 1)
            {
                var s = found[0];
                var bits = new List<string>();
                if (s.Group != null) bits.Add(s.Group.Replace('_', ' '));
                if (s.Hemisphere != null) bits.Add(s.Hemisphere);
                if (s.VolumeMl.HasValue) bits.Add(Num(s.VolumeMl.Value) + " ml");
                if (s.AreaCm2.HasValue) bits.Add(Num(s.AreaCm2.Value) + " cm²");
                return bits.Count == 0 ? s.Name : $"{s.Name}: {string.Join(", ", bits)}";
            }
            var text = $"{found.Count} structures";
            double ml = found.Where(s => s.VolumeMl.HasValue).Sum(s => s.VolumeMl.Value);
            double cm2 = found.Where(s => s.AreaCm2.HasValue).Sum(s => s.AreaCm2.Value);
            if (ml > 0) text += $", {Num(ml)} ml";
            if (cm2 > 0) text += $", {Num(cm2)} cm²";
            return text;
        }

        static string Num(double v)
        {
            return v.ToString(v >= 100 ? "0" : "0.0", CultureInfo.InvariantCulture);
        }

        static float Clamp01(float v)
        {
            if (float.IsNaN(v)) return 1f;
            return v < 0f ? 0f : v > 1f ? 1f : v;
        }

        ActionResult Changed(IReadOnlyList<StructureInfo> targets, string message)
        {
            Version++;
            return new ActionResult { Ok = true, Message = message, Targets = targets };
        }

        static ActionResult Failed(string message)
        {
            return new ActionResult { Ok = false, Message = message, Targets = new StructureInfo[0] };
        }
    }
}
