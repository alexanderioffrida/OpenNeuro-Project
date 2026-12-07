using System.Collections.Generic;
using System.Linq;
using NUnit.Framework;
using OpenNeuro.Core.Brain;

namespace OpenNeuro.UnityTests.Brain
{
    public class NameResolverTests
    {
        IReadOnlyList<StructureInfo> structures;
        NameResolver resolver;

        [OneTimeSetUp]
        public void Load()
        {
            structures = Manifest.Parse(ManifestTests.FixtureJson());
            resolver = new NameResolver(structures);
        }

        static string[] Names(ResolveResult r) { return r.Matches.Select(s => s.Name).ToArray(); }

        void Check(string phrase, MatchKind kind, params string[] names)
        {
            var r = resolver.Resolve(phrase);
            TestContext.WriteLine("{0,-24} {1,-7} \"{2}\"", phrase, r.Kind, r.Description);
            Assert.That(r.Kind, Is.EqualTo(kind), phrase);
            Assert.That(Names(r), Is.EquivalentTo(names), phrase);
            Assert.That(r.Description, Is.Not.Null.And.Not.Empty, phrase);
        }

        [Test] public void Exact() { Check("Left-Hippocampus", MatchKind.Exact, "Left-Hippocampus"); }
        [Test] public void ExactIgnoresCase() { Check("left-hippocampus", MatchKind.Exact, "Left-Hippocampus"); }
        [Test] public void NameWithHemisphere() { Check("left hippocampus", MatchKind.Name, "Left-Hippocampus"); }
        [Test] public void NameBothHemispheres() { Check("the hippocampus", MatchKind.Name, "Left-Hippocampus", "Right-Hippocampus"); }
        [Test] public void NameDropsGyrus() { Check("superior frontal gyrus", MatchKind.Name, "ctx-lh-superiorfrontal", "ctx-rh-superiorfrontal"); }
        [Test] public void NameCortexOneSide() { Check("right superior frontal", MatchKind.Name, "ctx-rh-superiorfrontal"); }
        [Test] public void NameJoinsWords() { Check("brain stem", MatchKind.Name, "Brain-Stem"); }
        [Test] public void ShortHemisphereWords() { Check("lh hippocampus", MatchKind.Name, "Left-Hippocampus"); }
        [Test] public void BothHemispheres() { Check("left and right hippocampus", MatchKind.Name, "Left-Hippocampus", "Right-Hippocampus"); }
        [Test] public void PrefixAndPunctuation() { Check("Right accumbens, please.", MatchKind.Prefix, "Right-Accumbens-area"); }

        [Test]
        public void GroupPlural()
        {
            Check("ventricles", MatchKind.Group, structures.Where(s => s.Group == "ventricle").Select(s => s.Name).ToArray());
            Assert.That(resolver.Resolve("ventricles").Matches.Count, Is.EqualTo(8));
        }

        [Test]
        public void GroupWithHemisphere()
        {
            var expected = structures.Where(s => s.Name.StartsWith("ctx-lh-")).Select(s => s.Name).ToArray();
            Assert.That(expected.Length, Is.EqualTo(32));
            Check("left cortex", MatchKind.Group, expected);
        }

        [Test]
        public void Lobe()
        {
            var r = resolver.Resolve("frontal lobe");
            Assert.That(r.Kind, Is.EqualTo(MatchKind.Lobe));
            Assert.That(r.Matches.Count, Is.EqualTo(20));
            Assert.That(r.Matches.All(s => s.Group == "cortex"), Is.True);
            Assert.That(r.Description, Is.EqualTo("20 frontal lobe patches"));
        }

        [Test]
        public void LobeWithHemisphere()
        {
            var r = resolver.Resolve("left temporal lobe");
            Assert.That(r.Kind, Is.EqualTo(MatchKind.Lobe));
            Assert.That(r.Matches.Count, Is.EqualTo(7));
            Assert.That(r.Matches.All(s => s.Hemisphere == "left" && s.Name.StartsWith("ctx-lh-")), Is.True);
        }

        [Test] public void Prefix() { Check("accumbens", MatchKind.Prefix, "Left-Accumbens-area", "Right-Accumbens-area"); }

        [Test]
        public void FuzzySuggestsBothHippocampiFirst()
        {
            var r = resolver.Resolve("hipocampus");
            Assert.That(r.Kind, Is.EqualTo(MatchKind.Fuzzy));
            Assert.That(r.Matches.Count, Is.InRange(2, NameResolver.MaxSuggestions));
            Assert.That(Names(r).Take(2), Is.EqualTo(new[] { "Left-Hippocampus", "Right-Hippocampus" }));
        }

        [Test] public void NoMatch() { Check("banana", MatchKind.None); }

        [TestCase(null)]
        [TestCase("")]
        [TestCase("   ")]
        [TestCase("the")]
        [TestCase("left")]
        [TestCase("?!")]
        [TestCase("area")]
        public void OddInputNeverThrows(string phrase)
        {
            var r = resolver.Resolve(phrase);
            Assert.That(r.Matches, Is.Not.Null);
            Assert.That(r.Description, Is.Not.Null);
        }

        [Test]
        public void DescriptionsAreSpeakable()
        {
            Assert.That(resolver.Resolve("Left-Hippocampus").Description, Is.EqualTo("Left-Hippocampus"));
            Assert.That(resolver.Resolve("superior frontal gyrus").Description, Is.EqualTo("both superior frontal patches"));
            Assert.That(resolver.Resolve("right superior frontal").Description, Is.EqualTo("right superior frontal"));
            Assert.That(resolver.Resolve("ventricles").Description, Is.EqualTo("8 ventricle structures"));
            Assert.That(resolver.Resolve("left cortex").Description, Is.EqualTo("32 left cortex patches"));
            Assert.That(resolver.Resolve("left temporal lobe").Description, Is.EqualTo("7 left temporal lobe patches"));
        }

        [Test]
        public void PrintDescriptionsForTheTicketTable()
        {
            foreach (var phrase in new[] { "Left-Hippocampus", "left hippocampus", "the hippocampus", "superior frontal gyrus",
                                           "right superior frontal", "brain stem", "ventricles", "left cortex", "frontal lobe",
                                           "left temporal lobe", "accumbens", "hipocampus", "banana" })
            {
                var r = resolver.Resolve(phrase);
                TestContext.Out.WriteLine("| `{0}` | {1} | {2} | {3} |", phrase, r.Kind, r.Matches.Count, r.Description);
            }
        }

        [Test]
        public void LobeTableMatchesTheFixtureCortex()
        {
            var cortex = structures.Where(s => s.Group == "cortex").ToList();
            Assert.That(cortex.Count, Is.EqualTo(31 * 2 + 2));
            var lobeRegions = NameResolver.Lobes.Values.SelectMany(r => r).ToList();
            Assert.That(lobeRegions, Is.Unique);
            Assert.That(lobeRegions.Count, Is.EqualTo(31));
            foreach (var prefix in new[] { "ctx-lh-", "ctx-rh-" })
            {
                var present = cortex.Where(s => s.Name.StartsWith(prefix)).Select(s => s.Name.Substring(prefix.Length));
                Assert.That(present, Is.EquivalentTo(lobeRegions.Concat(new[] { "medialwall" })), prefix);
            }
        }
    }
}
