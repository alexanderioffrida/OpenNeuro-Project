using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using NUnit.Framework;
using OpenNeuro.Core.Voice;

namespace OpenNeuro.UnityTests.Voice
{
    /// <summary>Records every call and returns "<method>:<args>"; can be told to throw.</summary>
    sealed class FakeScene : ISceneActions
    {
        public readonly List<string> Calls = new List<string>();
        public string ThrowMessage;
        public object LastArg;

        string Record(string method, object arg = null)
        {
            if (ThrowMessage != null) throw new InvalidOperationException(ThrowMessage);
            LastArg = arg;
            var call = arg == null ? method : method + ":" + Convert.ToString(arg, System.Globalization.CultureInfo.InvariantCulture);
            Calls.Add(call);
            return "said " + call;
        }

        public string Highlight(string region) { return Record("Highlight", region); }
        public string SetOpacity(string target, float alpha) { LastAlpha = alpha; return Record("SetOpacity", target); }
        public string Show(string target) { return Record("Show", target); }
        public string Hide(string target) { return Record("Hide", target); }
        public string Isolate(string target) { return Record("Isolate", target); }
        public string Inflate(float amount) { return Record("Inflate", amount); }
        public string ResetView() { return Record("ResetView"); }
        public string SceneState() { return Record("SceneState"); }
        public string QuizStart(string scope) { LastScope = scope; return Record("QuizStart", scope ?? "<null>"); }
        public string QuizAnswer(string guess) { return Record("QuizAnswer", guess); }

        public float LastAlpha = float.NaN;
        public string LastScope = "unset";
    }

    public class ToolRouterTests
    {
        FakeScene scene;
        ToolRouter router;

        [SetUp]
        public void Make()
        {
            scene = new FakeScene();
            router = new ToolRouter(scene);
        }

        [TestCase("highlight_region", "{\"region\": \"left hippocampus\"}", "Highlight:left hippocampus")]
        [TestCase("set_opacity", "{\"target\": \"cortex\", \"alpha\": 0.3}", "SetOpacity:cortex")]
        [TestCase("show", "{\"target\": \"all\"}", "Show:all")]
        [TestCase("hide", "{\"target\": \" cortex \"}", "Hide:cortex")]
        [TestCase("isolate", "{\"target\": \"ventricles\"}", "Isolate:ventricles")]
        [TestCase("inflate", "{\"amount\": 0.5}", "Inflate:0.5")]
        [TestCase("reset_scene", null, "ResetView")]
        [TestCase("get_scene_state", "{}", "SceneState")]
        [TestCase("quiz_start", "{\"scope\": \"frontal lobe\"}", "QuizStart:frontal lobe")]
        [TestCase("quiz_answer", "{\"guess\": \"thalamus\", \"confidence\": \"high\"}", "QuizAnswer:thalamus")]
        public void EachToolCallsTheRightMethod(string tool, string json, string call)
        {
            var reply = router.Handle(tool, json);
            Assert.That(reply.IsError, Is.False, reply.Result);
            Assert.That(scene.Calls, Is.EqualTo(new[] { call }));
            Assert.That(reply.Result, Is.EqualTo("said " + call));
        }

        [TestCase("0.3", 0.3f)]
        [TestCase("\"0.3\"", 0.3f)]
        [TestCase("30", 0.3f)]
        [TestCase("\"30\"", 0.3f)]
        [TestCase("150", 1f)]
        [TestCase("-1", 0f)]
        [TestCase("1", 1f)]
        [TestCase("0", 0f)]
        [TestCase("100", 1f)]
        public void OpacityNumbersAreLenient(string alpha, float expected)
        {
            var reply = router.Handle("set_opacity", "{\"target\": \"cortex\", \"alpha\": " + alpha + "}");
            Assert.That(reply.IsError, Is.False, reply.Result);
            Assert.That(scene.LastAlpha, Is.EqualTo(expected).Within(1e-6));
        }

        [TestCase("\"half\"")]
        [TestCase("true")]
        [TestCase("[0.5]")]
        [TestCase("\"NaN\"")]
        public void NonNumericOpacityIsAnError(string alpha)
        {
            var reply = router.Handle("set_opacity", "{\"target\": \"cortex\", \"alpha\": " + alpha + "}");
            Assert.That(reply.IsError, Is.True);
            Assert.That(reply.Result, Is.EqualTo("set_opacity needs alpha as a number from 0 to 1."));
            Assert.That(scene.Calls, Is.Empty);
        }

        [Test]
        public void InflateTakesPercentagesToo()
        {
            router.Handle("inflate", "{\"amount\": \"50\"}");
            Assert.That(scene.LastArg, Is.EqualTo(0.5f));
        }

        [TestCase("{}")]
        [TestCase("{\"scope\": \"\"}")]
        [TestCase("{\"scope\": \"   \"}")]
        [TestCase(null)]
        [TestCase("")]
        public void QuizStartWithoutScopePassesNull(string json)
        {
            var reply = router.Handle("quiz_start", json);
            Assert.That(reply.IsError, Is.False);
            Assert.That(scene.LastScope, Is.Null);
        }

        [Test]
        public void QuizStartWithScope()
        {
            router.Handle("quiz_start", "{\"scope\": \"frontal lobe\"}");
            Assert.That(scene.LastScope, Is.EqualTo("frontal lobe"));
        }

        [TestCase("{}")]
        [TestCase("{\"region\": \"\"}")]
        [TestCase("{\"region\": \"  \"}")]
        [TestCase("{\"region\": null}")]
        [TestCase("{\"region\": 5}")]
        [TestCase(null)]
        public void MissingRegionIsAnErrorAndTheSceneIsNotCalled(string json)
        {
            var reply = router.Handle("highlight_region", json);
            Assert.That(reply.IsError, Is.True);
            Assert.That(reply.Result, Is.EqualTo("highlight_region needs region."));
            Assert.That(scene.Calls, Is.Empty);
        }

        [Test]
        public void UnknownToolNames()
        {
            var r = router.Handle("make_coffee", "{}");
            Assert.That(r.IsError, Is.True);
            Assert.That(r.Result, Is.EqualTo("Unknown tool make_coffee."));
            Assert.That(router.Handle("Highlight_Region", "{\"region\": \"x\"}").IsError, Is.True);
            Assert.That(router.Handle(null, "{}").IsError, Is.True);
            Assert.That(router.Handle("", "{}").IsError, Is.True);
            Assert.That(scene.Calls, Is.Empty);
        }

        [TestCase("{")]
        [TestCase("[]")]
        [TestCase("\"region\"")]
        [TestCase("42")]
        [TestCase("{\"region\": \"x\"} trailing")]
        public void BadParameters(string json)
        {
            ToolReply r = null;
            Assert.DoesNotThrow(() => r = router.Handle("highlight_region", json));
            Assert.That(r.IsError, Is.True);
            Assert.That(r.Result, Is.EqualTo("Bad parameters for highlight_region."));
            Assert.That(router.Handle("reset_scene", json).Result, Is.EqualTo("Bad parameters for reset_scene."));
            Assert.That(scene.Calls, Is.Empty);
        }

        [Test]
        public void SceneExceptionsBecomeErrors()
        {
            scene.ThrowMessage = "no brain loaded";
            ToolReply r = null;
            Assert.DoesNotThrow(() => r = router.Handle("highlight_region", "{\"region\": \"thalamus\"}"));
            Assert.That(r.IsError, Is.True);
            Assert.That(r.Result, Is.EqualTo("Something went wrong in the scene: no brain loaded."));
            foreach (var name in ToolRouter.ToolNames)
                Assert.That(router.Handle(name, AllParameters).IsError, Is.True, name);
        }

        [Test]
        public void ToolNamesInOrder()
        {
            Assert.That(ToolRouter.ToolNames, Is.EqualTo(new[] {
                "highlight_region", "set_opacity", "show", "hide", "isolate", "inflate",
                "reset_scene", "get_scene_state", "quiz_start", "quiz_answer" }));
        }

        const string AllParameters = "{\"region\": \"x\", \"target\": \"x\", \"alpha\": 0.5, \"amount\": 0.5, "
                                     + "\"scope\": \"x\", \"guess\": \"x\"}";

        static JArray Tools()
        {
            var path = Path.Combine(TestContext.CurrentContext.TestDirectory, "voice", "tools.json");
            return JArray.Parse(File.ReadAllText(path));
        }

        [Test]
        public void ToolsJsonMatchesTheRouter()
        {
            var tools = Tools();
            Assert.That(tools.Select(t => (string)t["name"]), Is.EqualTo(ToolRouter.ToolNames));
            foreach (JObject tool in tools)
            {
                var name = (string)tool["name"];
                Assert.That(((string)tool["description"] ?? "").Trim(), Is.Not.Empty, name);
                var parameters = tool["parameters"] as JObject;
                Assert.That(parameters, Is.Not.Null, name);
                Assert.That((string)parameters["type"], Is.EqualTo("object"), name);
                var properties = parameters["properties"] as JObject;
                Assert.That(properties, Is.Not.Null, name);
                foreach (var prop in properties.Properties())
                {
                    Assert.That(((string)prop.Value["description"] ?? "").Trim(), Is.Not.Empty, name + "." + prop.Name);
                    Assert.That((string)prop.Value["type"], Is.EqualTo("string").Or.EqualTo("number"), name + "." + prop.Name);
                }
                var required = (parameters["required"] as JArray ?? new JArray()).Select(r => (string)r).ToList();
                foreach (var r in required)
                {
                    Assert.That(properties[r], Is.Not.Null, name + " requires " + r + " but doesn't define it");
                    // every required parameter is also required by the router
                    var without = new JObject();
                    foreach (var prop in properties.Properties())
                        if (prop.Name != r)
                            without[prop.Name] = (string)prop.Value["type"] == "number" ? (JToken)0.5 : "left hippocampus";
                    var reply = router.Handle(name, without.ToString());
                    Assert.That(reply.IsError, Is.True, name + " without " + r);
                    Assert.That(reply.Result, Is.EqualTo(name + " needs " + r + "."), name + " without " + r);
                }
                // and with everything the schema defines, the router accepts the call
                var all = new JObject();
                foreach (var prop in properties.Properties())
                    all[prop.Name] = (string)prop.Value["type"] == "number" ? (JToken)0.5 : "left hippocampus";
                Assert.That(router.Handle(name, all.ToString()).IsError, Is.False, name);
            }
        }
    }
}
