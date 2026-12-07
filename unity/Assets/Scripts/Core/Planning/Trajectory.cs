using System;
using System.Collections.Generic;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace OpenNeuro.Core.Planning
{
    public sealed class RegionRun
    {
        public string Name;
        public int Label;
        public double FromMm;
        public double ToMm;
    }

    public sealed class TrajectoryResult
    {
        public double[] EntryM, TargetM;
        public double MarginMm, StepMm, LengthMm;
        public int Samples;
        public string TargetLabel;
        public List<RegionRun> Regions;
        public double? MinVentricleMm, MinVentricleAtMm;
        public List<string> Flags;

        /// <summary>The same JSON as trajectory.py's evaluate (snake_case field names, values already rounded).</summary>
        public string ToJson()
        {
            var regions = new JArray();
            foreach (var r in Regions)
                regions.Add(new JObject
                {
                    ["name"] = r.Name, ["label"] = r.Label, ["from_mm"] = r.FromMm, ["to_mm"] = r.ToMm,
                });
            var o = new JObject
            {
                ["entry_m"] = new JArray(EntryM),
                ["target_m"] = new JArray(TargetM),
                ["margin_mm"] = MarginMm,
                ["step_mm"] = StepMm,
                ["length_mm"] = LengthMm,
                ["samples"] = Samples,
                ["target_label"] = TargetLabel,
                ["regions"] = regions,
                ["min_ventricle_mm"] = MinVentricleMm,
                ["min_ventricle_at_mm"] = MinVentricleAtMm,
                ["flags"] = new JArray(Flags),
            };
            return o.ToString(Formatting.None);
        }
    }

    /// <summary>
    /// Port of trajectory.py (ticket 005 rules 1-7). Inputs are in the glTF scene frame (metres), not Unity
    /// world space. Must reproduce tests/fixtures/trajectories/expected.json exactly, so keep the arithmetic
    /// in the same order as the Python reference.
    /// </summary>
    public static class Trajectory
    {
        public static TrajectoryResult Evaluate(VolumeData v, double[] entryM, double[] targetM,
                                                double marginMm = 3.0, double stepMm = 0.5)
        {
            if (entryM == null || entryM.Length != 3 || targetM == null || targetM.Length != 3)
                throw new ArgumentException("entry and target need 3 coordinates");
            if (!(stepMm > 0)) throw new ArgumentOutOfRangeException(nameof(stepMm), "must be positive");

            double dx = targetM[0] - entryM[0], dy = targetM[1] - entryM[1], dz = targetM[2] - entryM[2];
            double lengthMm = Math.Sqrt(dx * dx + dy * dy + dz * dz) * 1000;
            int samples = Math.Max(2, (int)Math.Ceiling(lengthMm / stepMm) + 1);
            var m = v.GltfToVoxel;

            var labels = new int[samples];
            var depths = new double[samples];
            double? minMm = null, minAt = null;
            bool entered = false, targetOutside = false;
            var voxel = new double[3];
            for (int s = 0; s < samples; s++)
            {
                double t = (double)s / (samples - 1);
                bool atTarget = s == samples - 1;  // the target exactly, not entry + d * 1
                double px = atTarget ? targetM[0] : entryM[0] + dx * t;
                double py = atTarget ? targetM[1] : entryM[1] + dy * t;
                double pz = atTarget ? targetM[2] : entryM[2] + dz * t;
                double depth = lengthMm * s / (samples - 1);
                for (int r = 0; r < 3; r++)
                    voxel[r] = m[r, 0] * px + m[r, 1] * py + m[r, 2] * pz + m[r, 3];
                depths[s] = depth;

                int i = (int)Math.Floor(voxel[0] + 0.5), j = (int)Math.Floor(voxel[1] + 0.5), k = (int)Math.Floor(voxel[2] + 0.5);
                bool inside = i >= 0 && i < v.Shape[0] && j >= 0 && j < v.Shape[1] && k >= 0 && k < v.Shape[2];
                if (!inside)
                {
                    labels[s] = 0;
                    targetOutside = s == samples - 1;
                    continue;
                }
                int label = v.LabelAt(i, j, k);
                labels[s] = label;
                if (v.VentricleLabels.Contains(label)) entered = true;
                double dist = Trilinear(v, voxel);
                if (minMm == null || dist < minMm.Value)
                {
                    minMm = dist;
                    minAt = depth;
                }
            }

            var regions = new List<RegionRun>();
            for (int s = 0; s < samples; s++)
            {
                if (labels[s] == 0) continue;
                if (s > 0 && labels[s - 1] == labels[s])
                    regions[regions.Count - 1].ToMm = Round(depths[s], 1);
                else
                    regions.Add(new RegionRun
                    {
                        Name = LabelName(v, labels[s]), Label = labels[s],
                        FromMm = Round(depths[s], 1), ToMm = Round(depths[s], 1),
                    });
            }

            var flags = new List<string>();
            if (entered) flags.Add("enters_ventricle");
            if (minMm != null && minMm.Value < marginMm) flags.Add("ventricle_margin");
            if (targetOutside) flags.Add("target_outside_volume");

            int last = labels[samples - 1];
            return new TrajectoryResult
            {
                EntryM = (double[])entryM.Clone(),
                TargetM = (double[])targetM.Clone(),
                MarginMm = marginMm,
                StepMm = stepMm,
                LengthMm = Round(lengthMm, 1),
                Samples = samples,
                TargetLabel = last != 0 ? LabelName(v, last) : null,
                Regions = regions,
                MinVentricleMm = minMm == null ? (double?)null : Round(minMm.Value, 2),
                MinVentricleAtMm = minAt == null ? (double?)null : Round(minAt.Value, 1),
                Flags = flags,
            };
        }

        static string LabelName(VolumeData v, int label)
        {
            string name;
            return v.Labels.TryGetValue(label, out name) ? name : "label-" + label;
        }

        static double Round(double x, int digits)
        {
            return Math.Round(x, digits, MidpointRounding.AwayFromZero);
        }

        /// <summary>Trilinear interpolation of the distance (mm) at a voxel coordinate clamped to [0, n - 1].</summary>
        static double Trilinear(VolumeData v, double[] voxel)
        {
            var lo = new int[3];
            var hi = new int[3];
            var f = new double[3];
            for (int a = 0; a < 3; a++)
            {
                int n = v.Shape[a];
                double c = Math.Min(Math.Max(voxel[a], 0.0), n - 1.0);
                int i = (int)Math.Floor(c);
                lo[a] = i;
                hi[a] = Math.Min(i + 1, n - 1);
                f[a] = c - i;
            }
            double fx = f[0], fy = f[1], fz = f[2];
            double c00 = Lerp(v.DistanceMmAt(lo[0], lo[1], lo[2]), v.DistanceMmAt(hi[0], lo[1], lo[2]), fx);
            double c10 = Lerp(v.DistanceMmAt(lo[0], hi[1], lo[2]), v.DistanceMmAt(hi[0], hi[1], lo[2]), fx);
            double c01 = Lerp(v.DistanceMmAt(lo[0], lo[1], hi[2]), v.DistanceMmAt(hi[0], lo[1], hi[2]), fx);
            double c11 = Lerp(v.DistanceMmAt(lo[0], hi[1], hi[2]), v.DistanceMmAt(hi[0], hi[1], hi[2]), fx);
            return Lerp(Lerp(c00, c10, fy), Lerp(c01, c11, fy), fz);
        }

        /// <summary>a + (b - a) * f, as in trajectory.py: exactly a when a == b.</summary>
        static double Lerp(double a, double b, double f)
        {
            return a + (b - a) * f;
        }
    }
}
