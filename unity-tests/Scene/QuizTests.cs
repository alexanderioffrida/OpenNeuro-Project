using System;
using System.Collections.Generic;
using System.Linq;
using NUnit.Framework;
using OpenNeuro.Core.Brain;
using OpenNeuro.Core.Scene;
using OpenNeuro.UnityTests.Brain;

namespace OpenNeuro.UnityTests.Scene
{
    public class QuizTests
    {
        IReadOnlyList<StructureInfo> structures;

        [SetUp]
        public void Load()
        {
            structures = Manifest.Parse(ManifestTests.FixtureJson());
        }

        static bool Excluded(StructureInfo s)
        {
            return s.Name.Contains("medialwall") || s.Name.Contains("choroid-plexus") || s.Name.Contains("WM-hypointensities");
        }

        static List<string> Deal(Quiz quiz, string scope, int count)
        {
            var names = new List<string> { quiz.Start(scope).Target.Name };
            while (names.Count < count) names.Add(quiz.Next().Target.Name);
            return names;
        }

        [Test]
        public void DefaultPoolIsTheFiveGroupsMinusExclusions()
        {
            var groups = new[] { "subcortical", "ventricle", "cerebellum", "brainstem", "cortex" };
            int expected = structures.Count(s => groups.Contains(s.Group) && !Excluded(s));
            var names = Deal(new Quiz(structures, 7), null, expected);
            Assert.That(names.Distinct().Count(), Is.EqualTo(expected));
            Assert.That(names.Any(n => n.Contains("medialwall") || n.Contains("choroid-plexus")), Is.False);
            Assert.That(names.All(n => groups.Contains(structures.First(s => s.Name == n).Group)), Is.True);
        }

        [Test]
        public void SameSeedSameSequenceDifferentSeedDifferentSequence()
        {
            var a = Deal(new Quiz(structures, 1), null, 10);
            var b = Deal(new Quiz(structures, 1), null, 10);
            var c = Deal(new Quiz(structures, 2), null, 10);
            Assert.That(b, Is.EqualTo(a));
            Assert.That(c, Is.Not.EqualTo(a));
        }

        [Test]
        public void NoRepeatsWithinAPass()
        {
            Assert.That(structures.Count(s => s.Group == "ventricle"), Is.EqualTo(8));
            var names = Deal(new Quiz(structures, 3), "ventricles", 6);
            Assert.That(names.Distinct().Count(), Is.EqualTo(6));
            Assert.That(names.Any(n => n.Contains("choroid-plexus")), Is.False);
        }

        [Test]
        public void ReshuffleNeverRepeatsTheLastQuestion()
        {
            for (int seed = 0; seed < 20; seed++)
            {
                var names = Deal(new Quiz(structures, seed), "hippocampus", 20);
                for (int i = 1; i < names.Count; i++)
                    Assert.That(names[i], Is.Not.EqualTo(names[i - 1]), "seed " + seed + ", question " + (i + 1));
                Assert.That(names.Distinct().Count(), Is.EqualTo(2));
            }
        }

        [Test]
        public void ScopeLobe()
        {
            var frontal = NameResolver.Lobes["frontal"];
            var names = Deal(new Quiz(structures, 4), "frontal lobe", 20);
            Assert.That(names.Distinct().Count(), Is.EqualTo(20));
            Assert.That(names.All(n => n.StartsWith("ctx-") && frontal.Contains(n.Substring(7))), Is.True);
        }

        [Test]
        public void UnknownScopeLeavesTheQuizAlone()
        {
            var quiz = new Quiz(structures, 5);
            var first = quiz.Start("left hippocampus");
            quiz.Answer("left hippocampus");
            var open = quiz.Next();
            var q = quiz.Start("spleen");
            Assert.That(q.Ok, Is.False);
            Assert.That(q.Target, Is.Null);
            Assert.That(q.Message, Is.EqualTo("I don't know the scope \"spleen\"."));
            Assert.That(quiz.Score, Is.EqualTo("1 out of 1"));
            Assert.That(quiz.Current, Is.SameAs(open));
            Assert.That(first.Ok, Is.True);
        }

        [Test]
        public void FuzzyScopeAndExcludedOnlyScopeFail()
        {
            var quiz = new Quiz(structures, 5);
            Assert.That(quiz.Start("hipocampus").Ok, Is.False);
            Assert.That(quiz.Start("left choroid plexus").Ok, Is.False);
            Assert.That(quiz.Current, Is.Null);
        }

        Quiz LeftHippocampus()
        {
            var quiz = new Quiz(structures, 6);
            var q = quiz.Start("left hippocampus");
            Assert.That(q.Ok, Is.True);
            Assert.That(q.Target.Name, Is.EqualTo("Left-Hippocampus"));
            Assert.That(q.Number, Is.EqualTo(1));
            Assert.That(q.Message, Is.EqualTo("Question 1. Which structure is highlighted?"));
            return quiz;
        }

        [TestCase("left hippocampus", AnswerKind.Correct, true, "Yes, that's Left-Hippocampus.")]
        [TestCase("Left-Hippocampus", AnswerKind.Correct, true, "Yes, that's Left-Hippocampus.")]
        [TestCase("left hipocampus", AnswerKind.Correct, true, "Yes, that's Left-Hippocampus.")]
        [TestCase("hippocampus", AnswerKind.CorrectSideMissing, true, "Yes, the left one: Left-Hippocampus.")]
        [TestCase("hipocampus", AnswerKind.CorrectSideMissing, true, "Yes, the left one: Left-Hippocampus.")]
        [TestCase("right hippocampus", AnswerKind.WrongSide, true, "Right structure, wrong side: it's Left-Hippocampus.")]
        [TestCase("subcortical", AnswerKind.TooBroad, false, "That's a whole group. Which structure exactly?")]
        [TestCase("temporal lobe", AnswerKind.TooBroad, false, "That's a whole group. Which structure exactly?")]
        [TestCase("blah", AnswerKind.NotUnderstood, false, null)]
        [TestCase("thalamos", AnswerKind.NotUnderstood, false, null)]
        [TestCase("", AnswerKind.NotUnderstood, false, null)]
        [TestCase("thalamus", AnswerKind.Wrong, true, "No, that's Left-Hippocampus.")]
        [TestCase("left thalamus", AnswerKind.Wrong, true, "No, that's Left-Hippocampus.")]
        public void AnswerKinds(string guess, AnswerKind kind, bool counted, string message)
        {
            var quiz = LeftHippocampus();
            var a = quiz.Answer(guess);
            Assert.That(a.Kind, Is.EqualTo(kind));
            Assert.That(a.Counted, Is.EqualTo(counted));
            Assert.That(a.Target.Name, Is.EqualTo("Left-Hippocampus"));
            if (message != null) Assert.That(a.Message, Is.EqualTo(message));
            Assert.That(a.Asked, Is.EqualTo(counted ? 1 : 0));
            bool correct = kind == AnswerKind.Correct || kind == AnswerKind.CorrectSideMissing;
            Assert.That(a.Correct, Is.EqualTo(correct ? 1 : 0));
            if (counted) Assert.That(quiz.Current, Is.Null);
            else Assert.That(quiz.Current, Is.Not.Null);
        }

        [Test]
        public void Score()
        {
            var quiz = LeftHippocampus();
            Assert.That(quiz.Answer("left hippocampus").Kind, Is.EqualTo(AnswerKind.Correct));
            quiz.Next();
            Assert.That(quiz.Answer("thalamus").Kind, Is.EqualTo(AnswerKind.Wrong));
            Assert.That(quiz.Next().Number, Is.EqualTo(3));
            var a = quiz.Answer("hippocampus");
            Assert.That(a.Kind, Is.EqualTo(AnswerKind.CorrectSideMissing));
            Assert.That(quiz.Score, Is.EqualTo("2 out of 3"));
            Assert.That(a.Correct, Is.EqualTo(2));
            Assert.That(a.Asked, Is.EqualTo(3));
        }

        [Test]
        public void StartResetsTheScore()
        {
            var quiz = LeftHippocampus();
            quiz.Answer("left hippocampus");
            quiz.Start(null);
            Assert.That(quiz.Score, Is.EqualTo("0 out of 0"));
            Assert.That(quiz.Current.Number, Is.EqualTo(1));
        }

        [Test]
        public void AnswerWithNoQuestion()
        {
            var quiz = new Quiz(structures, 8);
            var a = quiz.Answer("left hippocampus");
            Assert.That(a.Kind, Is.EqualTo(AnswerKind.NoQuestion));
            Assert.That(a.Counted, Is.False);
            Assert.That(a.Target, Is.Null);
            Assert.That(a.Message, Is.EqualTo("There's no question open. Say quiz me to start."));

            var closed = LeftHippocampus();
            closed.Answer("left hippocampus");
            Assert.That(closed.Answer("left hippocampus").Kind, Is.EqualTo(AnswerKind.NoQuestion));
            Assert.That(closed.Score, Is.EqualTo("1 out of 1"));
        }

        [Test]
        public void NullGuessIsNotUnderstood()
        {
            var quiz = LeftHippocampus();
            var a = quiz.Answer(null);
            Assert.That(a.Kind, Is.EqualTo(AnswerKind.NotUnderstood));
            Assert.That(a.Counted, Is.False);
            Assert.That(quiz.Current, Is.Not.Null);
        }

        [Test]
        public void NextBeforeStartIsStartNull()
        {
            var a = new Quiz(structures, 9).Next();
            var b = new Quiz(structures, 9).Start(null);
            Assert.That(a.Ok, Is.True);
            Assert.That(a.Target.Name, Is.EqualTo(b.Target.Name));
            Assert.That(a.Number, Is.EqualTo(1));
        }

        [Test]
        public void NothingThrowsOnOddInput()
        {
            var quiz = new Quiz(structures, 10);
            foreach (var s in new[] { null, "", "   ", "!!!", "left", "left right", "all", "\u00e9\u00e8", new string('x', 500) })
            {
                Assert.DoesNotThrow(() => quiz.Start(s));
                Assert.DoesNotThrow(() => quiz.Answer(s));
                Assert.DoesNotThrow(() => quiz.Next());
                Assert.DoesNotThrow(() => quiz.Answer(s));
            }
        }

        [Test]
        public void QuizzesDoNotShareRandomState()
        {
            var a = new Quiz(structures, 1);
            var b = new Quiz(structures, 1);
            var seqA = new List<string> { a.Start().Target.Name };
            Deal(new Quiz(structures, 99), null, 30);   // another quiz in between changes nothing
            var seqB = new List<string> { b.Start().Target.Name };
            for (int i = 0; i < 9; i++) { seqA.Add(a.Next().Target.Name); seqB.Add(b.Next().Target.Name); }
            Assert.That(seqB, Is.EqualTo(seqA));
        }
    }
}
