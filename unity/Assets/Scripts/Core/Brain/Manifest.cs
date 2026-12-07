using System;
using System.Collections.Generic;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace OpenNeuro.Core.Brain
{
    public sealed class StructureInfo
    {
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

    public static class Manifest
    {
        /// <summary>Parses a manifest.json array. Unknown fields are ignored.
        /// Throws FormatException (naming the entry index) on bad data.</summary>
        public static IReadOnlyList<StructureInfo> Parse(string json)
        {
            if (json == null) throw new FormatException("manifest: no JSON given");
            JToken root;
            try
            {
                root = JToken.Parse(json);
            }
            catch (JsonException e)
            {
                throw new FormatException("manifest: invalid JSON: " + e.Message, e);
            }
            if (!(root is JArray array)) throw new FormatException("manifest: expected a JSON array of entries");

            var result = new List<StructureInfo>(array.Count);
            for (int i = 0; i < array.Count; i++)
            {
                try
                {
                    result.Add(ParseEntry(array[i]));
                }
                catch (Exception e) when (e is FormatException || e is JsonException || e is InvalidCastException
                                          || e is ArgumentException || e is OverflowException)
                {
                    throw new FormatException("manifest entry " + i + ": " + e.Message, e);
                }
            }
            return result.AsReadOnly();
        }

        static StructureInfo ParseEntry(JToken token)
        {
            if (!(token is JObject o)) throw new FormatException("expected a JSON object");
            var hemisphere = OptionalString(o, "hemisphere");
            if (hemisphere != null && hemisphere != "left" && hemisphere != "right")
                throw new FormatException("'hemisphere' must be \"left\", \"right\" or null, not \"" + hemisphere + "\"");
            return new StructureInfo
            {
                Name = RequiredName(o),
                Label = Integer(Required(o, "label"), "label"),
                Group = OptionalString(o, "group"),
                Hemisphere = hemisphere,
                Color = Color(Required(o, "color")),
                VolumeMl = OptionalDouble(o, "volume_ml"),
                AreaCm2 = OptionalDouble(o, "area_cm2"),
                CentroidM = Centroid(Required(o, "centroid_m")),
                Triangles = Integer(Required(o, "triangles"), "triangles"),
                MorphTargets = MorphTargets(o),
            };
        }

        static JToken Required(JObject o, string key)
        {
            var value = o[key];
            if (value == null || value.Type == JTokenType.Null) throw new FormatException("missing '" + key + "'");
            return value;
        }

        static int Integer(JToken value, string key)
        {
            if (value.Type != JTokenType.Integer) throw new FormatException("'" + key + "' must be an integer");
            return value.Value<int>();
        }

        static string RequiredName(JObject o)
        {
            var value = Required(o, "name");
            if (value.Type != JTokenType.String || string.IsNullOrWhiteSpace((string)value))
                throw new FormatException("'name' must be a non-empty string");
            return (string)value;
        }

        static string OptionalString(JObject o, string key)
        {
            var value = o[key];
            if (value == null || value.Type == JTokenType.Null) return null;
            if (value.Type != JTokenType.String) throw new FormatException("'" + key + "' must be a string or null");
            return (string)value;
        }

        static double? OptionalDouble(JObject o, string key)
        {
            var value = o[key];
            if (value == null || value.Type == JTokenType.Null) return null;
            return value.Value<double>();
        }

        static byte[] Color(JToken value)
        {
            if (!(value is JArray a) || a.Count != 4) throw new FormatException("'color' must be [r, g, b, a]");
            var rgba = new byte[4];
            for (int c = 0; c < 4; c++)
            {
                int v = Integer(a[c], "color");
                if (v < 0 || v > 255) throw new FormatException("'color' values must be 0-255");
                rgba[c] = (byte)v;
            }
            return rgba;
        }

        static double[] Centroid(JToken value)
        {
            if (!(value is JArray a) || a.Count != 3) throw new FormatException("'centroid_m' must be [x, y, z]");
            return new[] { a[0].Value<double>(), a[1].Value<double>(), a[2].Value<double>() };
        }

        static string[] MorphTargets(JObject o)
        {
            var value = o["morph_targets"];
            if (value == null || value.Type == JTokenType.Null) return new string[0];
            if (!(value is JArray a)) throw new FormatException("'morph_targets' must be an array of strings");
            var names = new string[a.Count];
            for (int i = 0; i < a.Count; i++)
            {
                if (a[i].Type != JTokenType.String) throw new FormatException("'morph_targets' must be an array of strings");
                names[i] = (string)a[i];
            }
            return names;
        }
    }
}
