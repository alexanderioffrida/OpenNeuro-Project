using System;
using System.Collections.Generic;
using System.Linq;
using OpenNeuro.Core.Brain;

namespace OpenNeuro.Core.Scene
{
    public enum AnswerKind { Correct, CorrectSideMissing, WrongSide, Wrong, TooBroad, NotUnderstood, NoQuestion }

    public sealed class QuizQuestion
    {
        public bool Ok;                 // false: the scope matched nothing usable
        public StructureInfo Target;    // null when !Ok
        public int Number;              // 1-based question number in this quiz
        public string Message;          // speakable: "Question 3. Which structure is highlighted?" or why it failed
    }

    public sealed class QuizAnswer
    {
        public AnswerKind Kind;
        public bool Counted;            // true when the answer was scored (Correct, CorrectSideMissing, WrongSide, Wrong)
        public StructureInfo Target;    // the true answer (null for NoQuestion)
        public string Message;          // speakable, includes the true name when Counted
        public int Correct;             // score after this answer
        public int Asked;
    }

    /// <summary>
    /// "Quiz me": deals structures from a shuffled pool (no repeats until the pool runs out), marks spoken
    /// guesses leniently (a missing hemisphere or a speech-to-text slip still counts) and keeps score.
    /// Deterministic for a given seed. Nothing throws on user input.
    /// </summary>
    public sealed class Quiz
    {
        static readonly string[] DefaultGroups = { "subcortical", "ventricle", "cerebellum", "brainstem", "cortex" };
        static readonly string[] Excluded = { "medialwall", "choroid-plexus", "WM-hypointensities" };

        readonly IReadOnlyList<StructureInfo> structures;
        readonly NameResolver resolver;
        readonly Random random;

        List<StructureInfo> deck;   // the current pool, shuffled; null before a successful Start
        int dealt;
        StructureInfo lastAsked;
        int number;

        public Quiz(IReadOnlyList<StructureInfo> structures, int seed)
        {
            if (structures == null) throw new ArgumentNullException(nameof(structures));
            this.structures = structures.Where(s => s != null && s.Name != null).ToList().AsReadOnly();
            resolver = new NameResolver(this.structures);
            random = new Random(seed);
        }

        public QuizQuestion Current { get; private set; }
        public int Correct { get; private set; }
        public int Asked { get; private set; }
        public string Score { get { return Correct + " out of " + Asked; } }

        /// <summary>Starts a new quiz (score reset) on the default pool, or on what the scope resolves to.
        /// An unknown or empty scope fails and leaves the current quiz as it was.</summary>
        public QuizQuestion Start(string scope = null)
        {
            var trimmed = (scope ?? "").Trim();
            List<StructureInfo> pool;
            if (trimmed.Length == 0)
            {
                pool = structures.Where(s => s.Group != null && Array.IndexOf(DefaultGroups, s.Group) >= 0).ToList();
            }
            else
            {
                var r = resolver.Resolve(trimmed);
                pool = r.Kind == MatchKind.None || r.Kind == MatchKind.Fuzzy ? new List<StructureInfo>() : r.Matches.ToList();
            }
            pool = pool.Where(s => !IsExcluded(s)).ToList();
            if (pool.Count == 0)
                return new QuizQuestion { Ok = false, Message = "I don't know the scope \"" + trimmed + "\"." };

            deck = pool;
            Shuffle(deck);
            dealt = 0;
            lastAsked = null;
            number = 0;
            Correct = 0;
            Asked = 0;
            return Deal();
        }

        /// <summary>The next question in the same pool (Start(null) if no quiz has started).</summary>
        public QuizQuestion Next()
        {
            if (deck == null) return Start(null);
            return Deal();
        }

        public QuizAnswer Answer(string guess)
        {
            var question = Current;
            if (question == null)
                return Reply(AnswerKind.NoQuestion, null, "There's no question open. Say quiz me to start.");

            var target = question.Target;
            var core = Core(target.Name);
            var r = resolver.Resolve(guess ?? "");
            var kind = r.Kind;
            var matches = r.Matches;
            if (kind == MatchKind.Fuzzy)
            {
                // a speech-to-text slip ("hipocampus"): if the best suggestion is the target's structure, take
                // every suggestion of that structure as what was meant
                if (matches.Count > 0 && Core(matches[0].Name) == core)
                {
                    kind = MatchKind.Name;
                    matches = matches.Where(s => Core(s.Name) == core).ToList();
                }
                else
                {
                    kind = MatchKind.None;
                }
            }

            if (kind == MatchKind.None || matches.Count == 0)
                return Reply(AnswerKind.NotUnderstood, target, "I didn't catch a structure name. Try again.");
            if (kind == MatchKind.Group || kind == MatchKind.Lobe)
                return Reply(AnswerKind.TooBroad, target, "That's a whole group. Which structure exactly?");

            bool sameCore = matches.All(s => Core(s.Name) == core);
            bool hasTarget = matches.Contains(target);
            if (matches.Count == 1 && hasTarget)
                return Counted(AnswerKind.Correct, target, true, "Yes, that's " + target.Name + ".");
            if (hasTarget && sameCore)
                return Counted(AnswerKind.CorrectSideMissing, target, true,
                    "Yes, the " + (target.Hemisphere ?? "") + " one: " + target.Name + ".");
            if (sameCore)
                return Counted(AnswerKind.WrongSide, target, false, "Right structure, wrong side: it's " + target.Name + ".");
            return Counted(AnswerKind.Wrong, target, false, "No, that's " + target.Name + ".");
        }

        QuizQuestion Deal()
        {
            if (dealt == deck.Count)
            {
                Shuffle(deck);
                if (deck.Count > 1 && deck[0] == lastAsked)
                {
                    int j = 1 + random.Next(deck.Count - 1);
                    var swap = deck[0]; deck[0] = deck[j]; deck[j] = swap;
                }
                dealt = 0;
            }
            var target = deck[dealt++];
            lastAsked = target;
            number++;
            Current = new QuizQuestion
            {
                Ok = true,
                Target = target,
                Number = number,
                Message = "Question " + number + ". Which structure is highlighted?",
            };
            return Current;
        }

        void Shuffle(List<StructureInfo> list)
        {
            for (int i = list.Count - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                var swap = list[i]; list[i] = list[j]; list[j] = swap;
            }
        }

        QuizAnswer Counted(AnswerKind kind, StructureInfo target, bool correct, string message)
        {
            Asked++;
            if (correct) Correct++;
            Current = null;
            var answer = Reply(kind, target, message);
            answer.Counted = true;
            return answer;
        }

        QuizAnswer Reply(AnswerKind kind, StructureInfo target, string message)
        {
            return new QuizAnswer { Kind = kind, Target = target, Message = message, Correct = Correct, Asked = Asked };
        }

        static bool IsExcluded(StructureInfo s)
        {
            foreach (var word in Excluded)
                if (s.Name.IndexOf(word, StringComparison.OrdinalIgnoreCase) >= 0) return true;
            return false;
        }

        /// <summary>The name without its hemisphere prefix, lowercased, without '-' and '_' (as NameResolver does).</summary>
        static string Core(string name)
        {
            foreach (var prefix in new[] { "ctx-lh-", "ctx-rh-", "Left-", "Right-" })
                if (name.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) { name = name.Substring(prefix.Length); break; }
            return name.ToLowerInvariant().Replace("-", "").Replace("_", "");
        }
    }
}
