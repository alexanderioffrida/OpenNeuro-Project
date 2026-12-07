using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using NUnit.Framework;
using OpenNeuro.Core.Planning;

namespace OpenNeuro.UnityTests.Planning
{
    public class TrajectoryTests
    {
        static string Fixtures
        {
            get { return Path.Combine(TestContext.CurrentContext.TestDirectory, "trajectories"); }
        }

        static VolumeData volume;
        static JObject meta;
        static JObject expected;

        [OneTimeSetUp]
        public void Load()
        {
            volume = VolumeData.Load(Path.Combine(Fixtures, "volume"));
            meta = JObject.Parse(File.ReadAllText(Path.Combine(Fixtures, "volume", "volume.json")));
            expected = JObject.Parse(File.ReadAllText(Path.Combine(Fixtures, "expected.json")));
        }

        public static IEnumerable<TestCaseData> Cases()
        {
            var path = Path.Combine(TestContext.CurrentContext.TestDirectory, "trajectories", "cases.json");
            foreach (JObject c in JArray.Parse(File.ReadAllText(path)))
                yield return new TestCaseData(c).SetName("Case_" + (string)c["name"]);
        }

        static TrajectoryResult Run(JObject c)
        {
            return Trajectory.Evaluate(volume, c["entry_m"].ToObject<double[]>(), c["target_m"].ToObject<double[]>(),
                                       (double)c["margin_mm"], (double)c["step_mm"]);
        }

        [Test]
        public void LoadsTheFixtureVolume()
        {
            Assert.That(volume.Shape, Is.EqualTo(meta["shape"].ToObject<int[]>()));
            Assert.That(volume.Labels.Count, Is.EqualTo(((JObject)meta["labels"]).Count));
            Assert.That(volume.Labels[17], Is.EqualTo("Left-Hippocampus"));
            Assert.That(volume.VentricleLabels, Is.EquivalentTo(meta["ventricle_labels"].ToObject<int[]>()));
            Assert.That(volume.DistanceScaleMm, Is.EqualTo(0.1));
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                {
                    double sum = 0;
                    for (int n = 0; n < 4; n++) sum += volume.GltfToVoxel[r, n] * volume.VoxelToGltf[n, c];
                    Assert.That(sum, Is.EqualTo(r == c ? 1.0 : 0.0).Within(1e-12), "(" + r + ", " + c + ")");
                }
        }

        [Test]
        public void ReadsLittleEndianFortranOrder()
        {
            // make_fixtures.py: label 2 everywhere, the B box (i, j, k in 20..29) is 17, the slab k = 36..39 is 4
            Assert.That(volume.LabelAt(0, 0, 0), Is.EqualTo(2));
            Assert.That(volume.LabelAt(20, 29, 25), Is.EqualTo(17));
            Assert.That(volume.LabelAt(30, 25, 25), Is.EqualTo(2));
            Assert.That(volume.LabelAt(5, 40, 36), Is.EqualTo(4));
            Assert.That(volume.DistanceMmAt(5, 40, 37), Is.EqualTo(0.0));
            Assert.That(volume.DistanceMmAt(5, 40, 31), Is.EqualTo(5.0).Within(1e-12));
            Assert.That(volume.DistanceMmAt(5, 40, 0), Is.EqualTo(36.0).Within(1e-12));
        }

        [TestCaseSource(nameof(Cases))]
        public void MatchesExpectedJson(JObject c)
        {
            var e = (JObject)expected[(string)c["name"]];
            var r = Run(c);
            Assert.That(r.Samples, Is.EqualTo((int)e["samples"]));
            Assert.That(r.LengthMm, Is.EqualTo((double)e["length_mm"]));
            Assert.That(r.TargetLabel, Is.EqualTo((string)e["target_label"]));
            var regions = (JArray)e["regions"];
            Assert.That(r.Regions.Count, Is.EqualTo(regions.Count));
            for (int n = 0; n < regions.Count; n++)
            {
                Assert.That(r.Regions[n].Name, Is.EqualTo((string)regions[n]["name"]));
                Assert.That(r.Regions[n].Label, Is.EqualTo((int)regions[n]["label"]));
                Assert.That(r.Regions[n].FromMm, Is.EqualTo((double)regions[n]["from_mm"]));
                Assert.That(r.Regions[n].ToMm, Is.EqualTo((double)regions[n]["to_mm"]));
            }
            Assert.That(r.MinVentricleMm, Is.EqualTo((double?)e["min_ventricle_mm"]));
            Assert.That(r.MinVentricleAtMm, Is.EqualTo((double?)e["min_ventricle_at_mm"]));
            Assert.That(r.Flags, Is.EqualTo(e["flags"].ToObject<string[]>()));
        }

        [TestCaseSource(nameof(Cases))]
        public void ToJsonEqualsExpectedJson(JObject c)
        {
            var e = expected[(string)c["name"]];
            var actual = JToken.Parse(Run(c).ToJson());
            Assert.That(JToken.DeepEquals(actual, e), Is.True, actual.ToString() + "\n!=\n" + e.ToString());
        }

        [Test]
        public void MarginIsAParameter()
        {
            var near = Cases().Select(t => (JObject)t.Arguments[0]).Single(c => (string)c["name"] == "near_2mm");
            var r = Trajectory.Evaluate(volume, near["entry_m"].ToObject<double[]>(), near["target_m"].ToObject<double[]>(), 1.5);
            Assert.That(r.Flags, Is.Empty);
        }

        [Test]
        public void ThousandEvaluationsOfA100MmPathTakeUnderOneSecond()
        {
            var c = Cases().Select(t => (JObject)t.Arguments[0]).Single(x => (string)x["name"] == "through_B");
            var entry = c["entry_m"].ToObject<double[]>();
            var target = c["target_m"].ToObject<double[]>();
            var d = Enumerable.Range(0, 3).Select(a => target[a] - entry[a]).ToArray();
            double norm = Math.Sqrt(d.Sum(x => x * x));
            var far = Enumerable.Range(0, 3).Select(a => entry[a] + d[a] / norm * 0.1).ToArray();  // 100 mm
            Assert.That(Trajectory.Evaluate(volume, entry, far).LengthMm, Is.EqualTo(100.0));

            Trajectory.Evaluate(volume, entry, far);  // warm up the JIT
            var watch = Stopwatch.StartNew();
            for (int n = 0; n < 1000; n++) Trajectory.Evaluate(volume, entry, far);
            watch.Stop();
            Assert.That(watch.Elapsed.TotalSeconds, Is.LessThan(1.0));
            TestContext.WriteLine("1000 evaluations of a 100 mm path: " + watch.ElapsedMilliseconds + " ms");
        }

        [Test]
        public void GltfToVoxelIsBitIdenticalToPython()
        {
            // repr() of trajectory.load_volume(fixture).gltf_to_voxel[:3]
            var python = new double[,]
            {
                { -1000.0, 0.0, 0.0, 42.49999999999999 },
                { 0.0, 173.64817766693034, 984.8077530122081, -0.06188979038699216 },
                { 0.0, 984.8077530122081, -173.64817766693034, 28.442857972676478 },
            };
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 4; c++)
                    Assert.That(volume.GltfToVoxel[r, c], Is.EqualTo(python[r, c]), "(" + r + ", " + c + ")");
        }

        [Test]
        public void InvertIsExactForAnAxisAlignedGrid()
        {
            var inv = VolumeData.Invert(new double[,] { { -0.001, 0, 0, 0.0425 }, { 0, 0.001, 0, -0.012 }, { 0, 0, 0.001, 0.0335 }, { 0, 0, 0, 1 } });
            Assert.That(inv[0, 0], Is.EqualTo(-1000.0));
            Assert.That(inv[1, 1], Is.EqualTo(1000.0));
            Assert.That(inv[2, 2], Is.EqualTo(1000.0));
        }

        [Test]
        public void InvertRejectsANonAffineMatrix()
        {
            Assert.Throws<ArgumentException>(() => VolumeData.Invert(new double[,] { { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 }, { 1, 0, 0, 1 } }));
        }

        [Test]
        public void MatchesPythonOnAPathWhoseSamplesSitOnVoxelBoundaries()
        {
            // voxel (5, 25, 24.5) -> (45, 25, 24.5): every sample lies on a nearest-voxel rounding boundary in i
            // and k, so the result depends on the last bit of GltfToVoxel. Expected: trajectory.py's output.
            const string python = "{\"entry_m\": [0.0375, 0.0004689943904723527, 0.025365813472465408], \"target_m\": [-0.0025000000000000022, 0.0004689943904723527, 0.025365813472465408], \"margin_mm\": 3.0, \"step_mm\": 0.5, \"length_mm\": 40.0, \"samples\": 81, \"target_label\": \"Left-Cerebral-White-Matter\", \"regions\": [{\"name\": \"Left-Cerebral-White-Matter\", \"label\": 2, \"from_mm\": 0.0, \"to_mm\": 14.5}, {\"name\": \"Left-Hippocampus\", \"label\": 17, \"from_mm\": 15.0, \"to_mm\": 24.5}, {\"name\": \"Left-Cerebral-White-Matter\", \"label\": 2, \"from_mm\": 25.0, \"to_mm\": 40.0}], \"min_ventricle_mm\": 11.5, \"min_ventricle_at_mm\": 0.0, \"flags\": []}";
            var e = JObject.Parse(python);
            var r = Trajectory.Evaluate(volume, e["entry_m"].ToObject<double[]>(), e["target_m"].ToObject<double[]>());
            var actual = JToken.Parse(r.ToJson());
            Assert.That(JToken.DeepEquals(actual, e), Is.True, actual.ToString());
        }

        [Test]
        public void InvertMatchesAKnownInverse()
        {
            var m = new double[,] { { 0, 2, 0, 1 }, { 1, 0, 0, 2 }, { 0, 0, 4, 3 }, { 0, 0, 0, 1 } };
            var inv = VolumeData.Invert(m);
            var known = new double[,] { { 0, 1, 0, -2 }, { 0.5, 0, 0, -0.5 }, { 0, 0, 0.25, -0.75 }, { 0, 0, 0, 1 } };
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    Assert.That(inv[r, c], Is.EqualTo(known[r, c]).Within(1e-15));
        }
    }
}
