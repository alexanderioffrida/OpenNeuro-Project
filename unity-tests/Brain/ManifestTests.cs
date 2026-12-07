using System;
using System.IO;
using System.Linq;
using NUnit.Framework;
using OpenNeuro.Core.Brain;

namespace OpenNeuro.UnityTests.Brain
{
    public class ManifestTests
    {
        internal static string FixtureJson()
        {
            return File.ReadAllText(Path.Combine(TestContext.CurrentContext.TestDirectory, "fixtures", "manifest_sub-01_brain.json"));
        }

        const string Entry = "\"label\": 17, \"group\": \"subcortical\", \"hemisphere\": \"left\", "
                             + "\"color\": [220, 216, 20, 255], \"triangles\": 12, \"centroid_m\": [0.01, -0.02, 0.03]";

        [Test]
        public void ParsesTheRealManifest()
        {
            var structures = Manifest.Parse(FixtureJson());
            Assert.That(structures.Count, Is.EqualTo(97));

            var hippocampus = structures.Single(s => s.Name == "Left-Hippocampus");
            Assert.That(hippocampus.VolumeMl, Is.Not.Null);
            Assert.That(hippocampus.AreaCm2, Is.Null);
            Assert.That(hippocampus.Group, Is.EqualTo("subcortical"));
            Assert.That(hippocampus.Hemisphere, Is.EqualTo("left"));
            Assert.That(hippocampus.Color.Length, Is.EqualTo(4));
            Assert.That(hippocampus.CentroidM.Length, Is.EqualTo(3));
            Assert.That(hippocampus.MorphTargets, Is.Not.Null.And.Empty);

            var medialWall = structures.Single(s => s.Name == "ctx-lh-medialwall");
            Assert.That(medialWall.AreaCm2, Is.Not.Null);
            Assert.That(medialWall.VolumeMl, Is.Null);
            Assert.That(medialWall.Label, Is.EqualTo(1000));

            Assert.That(structures.All(s => s.MorphTargets != null), Is.True);
            Assert.That(structures.Count(s => s.Group == "cortex"), Is.EqualTo(64));
            Assert.That(structures.Count(s => s.Group == "ventricle"), Is.EqualTo(8));
        }

        [Test]
        public void ReadsMorphTargetsAndIgnoresUnknownFields()
        {
            var json = "[{\"name\": \"Left-Hippocampus\", " + Entry
                       + ", \"morph_targets\": [\"inflated\"], \"something_new\": {\"nested\": [1, 2]}}]";
            var s = Manifest.Parse(json).Single();
            Assert.That(s.MorphTargets, Is.EqualTo(new[] { "inflated" }));
            Assert.That(s.Label, Is.EqualTo(17));
            Assert.That(s.Color, Is.EqualTo(new byte[] { 220, 216, 20, 255 }));
            Assert.That(s.CentroidM, Is.EqualTo(new[] { 0.01, -0.02, 0.03 }));
            Assert.That(s.Triangles, Is.EqualTo(12));
        }

        [Test]
        public void NullGroupAndHemisphereAreAllowed()
        {
            var json = "[{\"name\": \"WM-hypointensities\", \"label\": 77, \"group\": null, \"hemisphere\": null, "
                       + "\"color\": [1, 2, 3, 255], \"triangles\": 5, \"centroid_m\": [0, 0, 0]}]";
            var s = Manifest.Parse(json).Single();
            Assert.That(s.Group, Is.Null);
            Assert.That(s.Hemisphere, Is.Null);
        }

        [Test]
        public void MissingNameThrowsWithTheEntryIndex()
        {
            var json = "[{\"name\": \"Left-Hippocampus\", " + Entry + "}, {" + Entry + "}]";
            var e = Assert.Throws<FormatException>(() => Manifest.Parse(json));
            StringAssert.Contains("entry 1", e.Message);
            StringAssert.Contains("name", e.Message);
        }

        [TestCase("\"label\": 17.5, \"color\": [1, 2, 3, 255], \"triangles\": 1")]
        [TestCase("\"label\": 17, \"color\": [-0.4, 2, 3, 255], \"triangles\": 1")]
        [TestCase("\"label\": 17, \"color\": [1, 2, 3, 256], \"triangles\": 1")]
        [TestCase("\"label\": 17, \"color\": [1, 2, 3, 255], \"triangles\": 1.5")]
        [TestCase("\"label\": \"17\", \"color\": [1, 2, 3, 255], \"triangles\": 1")]
        public void NonIntegerOrOutOfRangeNumbersThrow(string fields)
        {
            var json = "[{\"name\": \"x\", " + fields + ", \"centroid_m\": [0, 0, 0]}]";
            var e = Assert.Throws<FormatException>(() => Manifest.Parse(json));
            StringAssert.Contains("entry 0", e.Message);
        }

        [TestCase("{}")]
        [TestCase("not json")]
        [TestCase("[{\"name\": \"x\", \"label\": 1, \"color\": [1, 2, 3], \"triangles\": 1, \"centroid_m\": [0, 0, 0]}]")]
        public void BadDocumentsThrowFormatException(string json)
        {
            Assert.Throws<FormatException>(() => Manifest.Parse(json));
        }
    }
}
