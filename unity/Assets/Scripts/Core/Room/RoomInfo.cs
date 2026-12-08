using System;
using System.Collections.Generic;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace OpenNeuro.Core.Room
{
    /// <summary>The desk top found in the room scan (glTF axes, metres, floor at y = 0).</summary>
    public sealed class DeskInfo
    {
        public double HeightM;
        public double[] CenterM;      // length 3, glTF frame
        public double[] SizeM;        // length 2, long side first
        public double YawDeg;         // glTF frame, [0, 180)
        public double AreaM2;
    }

    /// <summary>The fields of room.json (room_geometry.room_frame plus video_to_scan.py's report) that Unity uses.</summary>
    public sealed class RoomInfo
    {
        public double? CeilingM;
        public bool CeilingFound;
        public string ScaledFrom;     // "ceiling" | "desk"
        public DeskInfo Desk;         // null when no desk was found
        public double? CheckDeskHeightM;
        public double? CheckCeilingHeightM;
        public double[] SizeM;        // length 3 or null
        public string[] Warnings;     // never null

        /// <summary>Parses room.json. Unknown keys are ignored. Throws FormatException naming the field on bad data.</summary>
        public static RoomInfo Parse(string json)
        {
            if (json == null) throw new FormatException("room.json: no JSON given");
            JToken root;
            try
            {
                root = JToken.Parse(json);
            }
            catch (JsonException e)
            {
                throw new FormatException("room.json: invalid JSON: " + e.Message, e);
            }
            if (!(root is JObject o)) throw new FormatException("room.json: expected a JSON object");

            var room = new RoomInfo
            {
                CeilingM = OptionalNumber(o, "ceiling_m", "ceiling_m"),
                CeilingFound = OptionalBool(o, "ceiling_found"),
                ScaledFrom = OptionalString(o, "scaled_from", "scaled_from"),
                SizeM = OptionalVector(o, "size_m", 3, "size_m"),
                Warnings = Strings(o, "warnings"),
            };

            var check = o["check"];
            if (check != null && check.Type != JTokenType.Null)
            {
                if (!(check is JObject c)) throw new FormatException("room.json: check must be an object");
                room.CheckDeskHeightM = OptionalNumber(c, "desk_height_m", "check.desk_height_m");
                room.CheckCeilingHeightM = OptionalNumber(c, "ceiling_height_m", "check.ceiling_height_m");
            }

            var desk = o["desk"];
            if (desk != null && desk.Type != JTokenType.Null)
            {
                if (!(desk is JObject d)) throw new FormatException("room.json: desk must be an object or null");
                room.Desk = new DeskInfo
                {
                    HeightM = Number(d, "height_m", "desk.height_m"),
                    CenterM = Vector(d, "center_m", 3, "desk.center_m"),
                    SizeM = Vector(d, "size_m", 2, "desk.size_m"),
                    YawDeg = Number(d, "yaw_deg", "desk.yaw_deg"),
                    AreaM2 = Number(d, "area_m2", "desk.area_m2"),
                };
            }
            return room;
        }

        static bool IsNumber(JToken t)
        {
            return t != null && (t.Type == JTokenType.Integer || t.Type == JTokenType.Float);
        }

        static double Number(JObject o, string key, string field)
        {
            var t = o[key];
            if (t == null || t.Type == JTokenType.Null) throw new FormatException("room.json: " + field + " is missing");
            if (!IsNumber(t)) throw new FormatException("room.json: " + field + " must be a number");
            return t.Value<double>();
        }

        static double? OptionalNumber(JObject o, string key, string field)
        {
            var t = o[key];
            if (t == null || t.Type == JTokenType.Null) return null;
            if (!IsNumber(t)) throw new FormatException("room.json: " + field + " must be a number or null");
            return t.Value<double>();
        }

        static double[] Vector(JObject o, string key, int length, string field)
        {
            var t = o[key];
            if (t == null || t.Type == JTokenType.Null) throw new FormatException("room.json: " + field + " is missing");
            return ToVector(t, length, field);
        }

        static double[] OptionalVector(JObject o, string key, int length, string field)
        {
            var t = o[key];
            if (t == null || t.Type == JTokenType.Null) return null;
            return ToVector(t, length, field);
        }

        static double[] ToVector(JToken t, int length, string field)
        {
            if (!(t is JArray a) || a.Count != length)
                throw new FormatException("room.json: " + field + " must be an array of " + length + " numbers");
            var v = new double[length];
            for (int i = 0; i < length; i++)
            {
                if (!IsNumber(a[i]))
                    throw new FormatException("room.json: " + field + " must be an array of " + length + " numbers");
                v[i] = a[i].Value<double>();
            }
            return v;
        }

        static bool OptionalBool(JObject o, string key)
        {
            var t = o[key];
            if (t == null || t.Type == JTokenType.Null) return false;
            if (t.Type != JTokenType.Boolean) throw new FormatException("room.json: " + key + " must be true or false");
            return t.Value<bool>();
        }

        static string OptionalString(JObject o, string key, string field)
        {
            var t = o[key];
            if (t == null || t.Type == JTokenType.Null) return null;
            if (t.Type != JTokenType.String) throw new FormatException("room.json: " + field + " must be a string");
            return t.Value<string>();
        }

        static string[] Strings(JObject o, string key)
        {
            var t = o[key];
            if (t == null || t.Type == JTokenType.Null) return new string[0];
            if (!(t is JArray a)) throw new FormatException("room.json: " + key + " must be an array of strings");
            var result = new List<string>(a.Count);
            foreach (var item in a)
            {
                if (item.Type != JTokenType.String) throw new FormatException("room.json: " + key + " must be an array of strings");
                result.Add(item.Value<string>());
            }
            return result.ToArray();
        }
    }
}
