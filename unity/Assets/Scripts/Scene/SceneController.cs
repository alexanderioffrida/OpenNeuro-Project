using System;
using System.Collections.Generic;
using System.Linq;
using OpenNeuro.Core.Brain;
using OpenNeuro.Core.Scene;
using UnityEngine;

namespace OpenNeuro.SceneGlue
{
    /// <summary>
    /// The one API that the keyboard panel, inspector and (later) the voice agent's tools all call. Every
    /// method takes a spoken-style target ("left hippocampus", "cortex", "frontal lobe", "all") and returns a
    /// short sentence to show or say. The state lives in <see cref="ViewState"/> (pure C#, tested in
    /// unity-tests); this class copies it onto materials and frames the camera.
    /// </summary>
    public class SceneController : MonoBehaviour
    {
        public BrainLoader brain;
        public OrbitCamera orbit;
        [Tooltip("Highlight pulses per second (×2π)")]
        public float pulseSpeed = 3f;
        [Tooltip("How far a highlight pulses towards white, 0..1")]
        public float pulseStrength = 0.35f;

        public ViewState View { get; private set; }

        /// <summary>Every result message, for the panel (and later the voice agent's transcript).</summary>
        public event Action<string> Said;

        int appliedVersion = -1;

        void Start()
        {
            if (brain == null) brain = FindAnyObjectByType<BrainLoader>();
            if (orbit == null) orbit = FindAnyObjectByType<OrbitCamera>();
            if (brain.IsLoaded) OnLoaded();
            else brain.Loaded += OnLoaded;
        }

        void OnDestroy()
        {
            if (brain != null) brain.Loaded -= OnLoaded;
        }

        void OnLoaded()
        {
            View = new ViewState(brain.Structures.Where(s => brain.Parts.ContainsKey(s.Name)).ToList());
            appliedVersion = -1;
            Frame(View.Structures);
            Say($"Loaded {View.Structures.Count} structures.");
        }

        public string Highlight(string target) { return Run(v => v.Highlight(target)); }
        public string SetOpacity(string target, float alpha) { return Run(v => v.SetOpacity(target, alpha)); }
        public string Show(string target) { return Run(v => v.Show(target)); }
        public string Hide(string target) { return Run(v => v.Hide(target)); }
        public string Isolate(string target) { return Run(v => v.Isolate(target)); }
        public string ResetView() { return Run(v => v.Reset()); }   // not "Reset": that name is a Unity editor callback

        string Run(Func<ViewState, ActionResult> action)
        {
            if (View == null) return Say("The brain is still loading.");
            var r = action(View);
            if (r.Targets.Count > 0) Frame(r.Targets);
            return Say(r.Message);
        }

        string Say(string message)
        {
            Said?.Invoke(message);
            return message;
        }

        public void Frame(IEnumerable<StructureInfo> targets)
        {
            if (orbit == null) return;
            var roots = targets.Where(s => brain.Parts.ContainsKey(s.Name)).Select(s => brain.Parts[s.Name].Root);
            if (BrainBounds.TryGet(roots, out var b)) orbit.FocusOn(b);
        }

        void LateUpdate()
        {
            if (View == null) return;
            bool changed = View.Version != appliedVersion;
            if (!changed && View.Selection.Count == 0) return;
            float pulse = pulseStrength * (0.5f + 0.5f * Mathf.Sin(Time.time * pulseSpeed * 2f * Mathf.PI));
            foreach (var part in brain.Parts.Values)
            {
                var state = View[part.Info.Name];
                if (!changed && !state.Highlighted) continue;
                bool on = state.Visible && state.Alpha > 0.001f;
                foreach (var r in part.Renderers) r.enabled = on;
                if (on) BrainMaterials.Apply(part.Material, part.BaseColor, state.Alpha, state.Highlighted ? pulse : 0f);
            }
            appliedVersion = View.Version;
        }
    }
}
