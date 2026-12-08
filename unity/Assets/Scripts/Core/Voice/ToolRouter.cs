using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace OpenNeuro.Core.Voice
{
    public sealed class ToolReply
    {
        public bool IsError;     // true: bad tool name or parameters (send back as an error result)
        public string Result;    // always set, speakable
    }

    /// <summary>
    /// Turns an ElevenLabs client tool call (name + JSON parameters) into a call on the scene and returns what
    /// the agent should say. The tool definitions the agent sees are voice/tools.json; a test keeps the two in
    /// sync. Handle never throws.
    /// </summary>
    public sealed class ToolRouter
    {
        static readonly string[] Names =
        {
            "highlight_region", "set_opacity", "show", "hide", "isolate", "inflate",
            "reset_scene", "get_scene_state", "quiz_start", "quiz_answer",
        };

        readonly ISceneActions scene;

        public ToolRouter(ISceneActions scene)
        {
            this.scene = scene ?? throw new ArgumentNullException(nameof(scene));
        }

        /// <summary>The tool names, in the same order as voice/tools.json.</summary>
        public static IReadOnlyList<string> ToolNames { get { return Array.AsReadOnly(Names); } }

        public ToolReply Handle(string toolName, string parametersJson)
        {
            if (toolName == null || Array.IndexOf(Names, toolName) < 0)
                return Error("Unknown tool " + (string.IsNullOrEmpty(toolName) ? "(no name)" : toolName) + ".");

            JObject p;
            if (!TryParse(parametersJson, out p)) return Error("Bad parameters for " + toolName + ".");

            try
            {
                switch (toolName)
                {
                    case "highlight_region":
                        return Call(toolName, p, "region", scene.Highlight);
                    case "set_opacity":
                    {
                        string target;
                        float alpha;
                        string fail;
                        if ((fail = RequiredString(toolName, p, "target", out target)) != null) return Error(fail);
                        if ((fail = RequiredFraction(toolName, p, "alpha", out alpha)) != null) return Error(fail);
                        return Ok(scene.SetOpacity(target, alpha));
                    }
                    case "show":
                        return Call(toolName, p, "target", scene.Show);
                    case "hide":
                        return Call(toolName, p, "target", scene.Hide);
                    case "isolate":
                        return Call(toolName, p, "target", scene.Isolate);
                    case "inflate":
                    {
                        float amount;
                        string fail = RequiredFraction(toolName, p, "amount", out amount);
                        if (fail != null) return Error(fail);
                        return Ok(scene.Inflate(amount));
                    }
                    case "reset_scene":
                        return Ok(scene.ResetView());
                    case "get_scene_state":
                        return Ok(scene.SceneState());
                    case "quiz_start":
                    {
                        var scope = p["scope"] != null && p["scope"].Type == JTokenType.String
                            ? p["scope"].Value<string>().Trim() : "";
                        return Ok(scene.QuizStart(scope.Length == 0 ? null : scope));
                    }
                    case "quiz_answer":
                        return Call(toolName, p, "guess", scene.QuizAnswer);
                }
            }
            catch (Exception e)
            {
                return Error("Something went wrong in the scene: " + (e.Message ?? "").TrimEnd('.', ' ') + ".");
            }
            return Error("Unknown tool " + toolName + ".");
        }

        static ToolReply Call(string tool, JObject p, string param, Func<string, string> action)
        {
            string value;
            string fail = RequiredString(tool, p, param, out value);
            return fail != null ? Error(fail) : Ok(action(value));
        }

        static bool TryParse(string json, out JObject parameters)
        {
            parameters = null;
            if (string.IsNullOrWhiteSpace(json))
            {
                parameters = new JObject();
                return true;
            }
            try
            {
                using (var reader = new JsonTextReader(new StringReader(json)) { DateParseHandling = DateParseHandling.None })
                {
                    var token = JToken.ReadFrom(reader);
                    while (reader.Read())
                        if (reader.TokenType != JsonToken.Comment) return false;   // trailing content
                    parameters = token as JObject;
                    return parameters != null;
                }
            }
            catch (JsonException)
            {
                return false;
            }
        }

        /// <summary>null on success, else the speakable error.</summary>
        static string RequiredString(string tool, JObject p, string param, out string value)
        {
            value = null;
            var t = p[param];
            if (t == null || t.Type != JTokenType.String) return tool + " needs " + param + ".";
            value = t.Value<string>().Trim();
            return value.Length == 0 ? tool + " needs " + param + "." : null;
        }

        /// <summary>A number from 0 to 1. Lenient, because LLMs vary: a JSON number or a numeric string; a value
        /// in (1, 100] is a percentage; anything else is clamped to [0, 1].</summary>
        static string RequiredFraction(string tool, JObject p, string param, out float value)
        {
            value = 0f;
            var t = p[param];
            if (t == null || t.Type == JTokenType.Null) return tool + " needs " + param + ".";
            double v;
            if (t.Type == JTokenType.Integer || t.Type == JTokenType.Float)
                v = t.Value<double>();
            else if (t.Type == JTokenType.String)
            {
                var s = t.Value<string>().Trim();
                if (s.Length == 0) return tool + " needs " + param + ".";
                if (!double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out v)) v = double.NaN;
            }
            else
                v = double.NaN;
            if (double.IsNaN(v) || double.IsInfinity(v)) return tool + " needs " + param + " as a number from 0 to 1.";
            if (v > 1 && v <= 100) v /= 100;
            value = (float)(v < 0 ? 0 : v > 1 ? 1 : v);
            return null;
        }

        static ToolReply Ok(string result)
        {
            return new ToolReply { IsError = false, Result = result ?? "" };
        }

        static ToolReply Error(string message)
        {
            return new ToolReply { IsError = true, Result = message };
        }
    }
}
