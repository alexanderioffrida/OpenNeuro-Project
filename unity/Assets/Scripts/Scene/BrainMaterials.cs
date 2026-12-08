using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace OpenNeuro.SceneGlue
{
    /// <summary>Per-structure URP Lit materials, switched between opaque and transparent at runtime.</summary>
    public static class BrainMaterials
    {
        static readonly int BaseColorId = Shader.PropertyToID("_BaseColor");
        static readonly int SmoothnessId = Shader.PropertyToID("_Smoothness");

        public static Material Create(Material template, Color color)
        {
            Material m;
            if (template != null)
            {
                m = new Material(template);
            }
            else
            {
                var shader = Shader.Find("Universal Render Pipeline/Lit");
                if (shader == null)
                    throw new InvalidOperationException("URP Lit shader not found. Is this a URP project? Otherwise assign BrainLoader.baseMaterial.");
                m = new Material(shader);
                if (m.HasProperty(SmoothnessId)) m.SetFloat(SmoothnessId, 0.3f);
            }
            m.SetColor(BaseColorId, color);
            return m;
        }

        /// <summary>Colour, opacity and highlight pulse (0..1 towards white) for one structure.</summary>
        public static void Apply(Material m, Color baseColor, float alpha, float pulse)
        {
            SetTransparent(m, alpha < 0.999f);
            var c = pulse > 0f ? Color.Lerp(baseColor, Color.white, pulse) : baseColor;
            c.a = alpha;
            m.SetColor(BaseColorId, c);
        }

        static readonly Dictionary<Material, bool> transparent = new Dictionary<Material, bool>();

        /// <summary>The same switch URP's material inspector makes for Surface Type Opaque/Transparent.</summary>
        static void SetTransparent(Material m, bool on)
        {
            if (transparent.TryGetValue(m, out var current) && current == on) return;
            transparent[m] = on;
            m.SetFloat("_Surface", on ? 1f : 0f);
            m.SetFloat("_Blend", 0f);   // alpha blending
            m.SetFloat("_SrcBlend", (float)(on ? BlendMode.SrcAlpha : BlendMode.One));
            m.SetFloat("_DstBlend", (float)(on ? BlendMode.OneMinusSrcAlpha : BlendMode.Zero));
            m.SetFloat("_SrcBlendAlpha", (float)BlendMode.One);
            m.SetFloat("_DstBlendAlpha", (float)(on ? BlendMode.OneMinusSrcAlpha : BlendMode.Zero));
            m.SetFloat("_ZWrite", on ? 0f : 1f);
            m.SetOverrideTag("RenderType", on ? "Transparent" : "Opaque");
            m.renderQueue = on ? (int)RenderQueue.Transparent : -1;
            if (on) m.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
            else m.DisableKeyword("_SURFACE_TYPE_TRANSPARENT");
        }
    }
}
