using System.Linq;
using NUnit.Framework;
using OpenNeuro.Core.Brain;
using OpenNeuro.Core.Scene;
using OpenNeuro.UnityTests.Brain;

namespace OpenNeuro.UnityTests.Scene
{
    public class ViewStateTests
    {
        ViewState view;

        [SetUp]
        public void Load()
        {
            view = new ViewState(Manifest.Parse(ManifestTests.FixtureJson()));
        }

        PartState P(string name) { return view[name]; }

        [Test]
        public void StartsAllVisibleAndOpaque()
        {
            Assert.That(view.Structures.All(s => P(s.Name).Visible && P(s.Name).Alpha == 1f && !P(s.Name).Highlighted));
        }

        [Test]
        public void HighlightingADeepStructureFadesOccludersOnly()
        {
            var r = view.Highlight("left hippocampus");
            Assert.That(r.Ok, Is.True);
            Assert.That(r.Targets.Select(s => s.Name), Is.EqualTo(new[] { "Left-Hippocampus" }));
            StringAssert.StartsWith("Left-Hippocampus: subcortical, left, ", r.Message);
            StringAssert.EndsWith(" ml", r.Message);
            Assert.That(P("Left-Hippocampus").Highlighted, Is.True);
            Assert.That(P("ctx-lh-superiorfrontal").Alpha, Is.EqualTo(view.FadeAlpha));
            Assert.That(P("Left-Cerebral-White-Matter").Alpha, Is.EqualTo(view.FadeAlpha));
            Assert.That(P("Right-Hippocampus").Alpha, Is.EqualTo(1f));
            Assert.That(P("Left-Lateral-Ventricle").Alpha, Is.EqualTo(1f));
        }

        [Test]
        public void HighlightingCortexDoesNotFade()
        {
            var r = view.Highlight("left superior frontal");
            Assert.That(r.Ok, Is.True);
            Assert.That(P("ctx-lh-superiorfrontal").Highlighted, Is.True);
            Assert.That(P("ctx-lh-precentral").Alpha, Is.EqualTo(1f));
        }

        [Test]
        public void ANewHighlightClearsTheOldOne()
        {
            view.Highlight("left hippocampus");
            view.Highlight("left precentral");
            Assert.That(P("Left-Hippocampus").Highlighted, Is.False);
            Assert.That(P("ctx-lh-superiorfrontal").Alpha, Is.EqualTo(1f));
            Assert.That(view.Selection.Select(s => s.Name), Is.EqualTo(new[] { "ctx-lh-precentral" }));
        }

        [Test]
        public void HighlightShowsAHiddenTarget()
        {
            view.Hide("hippocampus");
            view.Highlight("right hippocampus");
            Assert.That(P("Right-Hippocampus").Visible, Is.True);
            Assert.That(P("Left-Hippocampus").Visible, Is.False);
        }

        [Test]
        public void UnknownAndFuzzyNamesChangeNothing()
        {
            int v = view.Version;
            var none = view.Highlight("spleen");
            Assert.That(none.Ok, Is.False);
            StringAssert.Contains("couldn't find", none.Message);
            var fuzzy = view.Highlight("hipocampus");
            Assert.That(fuzzy.Ok, Is.False);
            StringAssert.Contains("Did you mean", fuzzy.Message);
            StringAssert.Contains("Hippocampus", fuzzy.Message);
            Assert.That(view.Version, Is.EqualTo(v));
            Assert.That(fuzzy.Targets, Is.Empty);
        }

        [Test]
        public void SetOpacityClampsAndAcceptsGroupsAndAll()
        {
            var r = view.SetOpacity("cortex", 0.3f);
            Assert.That(r.Ok, Is.True);
            Assert.That(r.Message, Is.EqualTo("cortex (64 structures) opacity 30%"));
            Assert.That(P("ctx-rh-insula").Alpha, Is.EqualTo(0.3f));
            Assert.That(P("Left-Thalamus").Alpha, Is.EqualTo(1f));
            view.SetOpacity("all", 2f);
            Assert.That(view.Structures.All(s => P(s.Name).Alpha == 1f));
            view.SetOpacity("Left-Thalamus", -1f);
            Assert.That(P("Left-Thalamus").Alpha, Is.EqualTo(0f));
        }

        [Test]
        public void IsolateHidesEverythingElse()
        {
            var r = view.Isolate("ventricles");
            Assert.That(r.Targets.Count, Is.EqualTo(8));
            Assert.That(view.Structures.Count(s => P(s.Name).Visible), Is.EqualTo(8));
            Assert.That(P("Left-Lateral-Ventricle").Visible, Is.True);
        }

        [Test]
        public void ResetRestoresEverything()
        {
            view.Highlight("left hippocampus");
            view.Isolate("ventricles");
            view.SetOpacity("ventricles", 0.5f);
            var r = view.Reset();
            Assert.That(r.Targets.Count, Is.EqualTo(view.Structures.Count));
            Assert.That(view.Structures.All(s => P(s.Name).Visible && P(s.Name).Alpha == 1f && !P(s.Name).Highlighted));
            Assert.That(view.Selection, Is.Empty);
        }

        [Test]
        public void EveryChangeBumpsTheVersion()
        {
            int v = view.Version;
            view.Show("all");
            view.Hide("csf");
            view.Highlight("thalamus");
            Assert.That(view.Version, Is.EqualTo(v + 3));
        }

        [Test]
        public void DescribeSumsGroups()
        {
            var r = view.Highlight("hippocampus");
            StringAssert.StartsWith("2 structures, ", r.Message);
            StringAssert.EndsWith(" ml", r.Message);
        }
    }
}
