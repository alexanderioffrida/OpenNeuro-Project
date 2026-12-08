using System;
using System.Collections.Generic;
using System.Globalization;

namespace OpenNeuro.Core.Room
{
    /// <summary>Where the brain goes: the desk-top centre and orientation in Unity's frame.</summary>
    public sealed class DeskAnchor
    {
        public double[] PositionUnity;   // length 3: desk-top centre, Unity frame (glTF with X negated)
        public double YawUnityDeg;       // [0, 180): Unity rotation about +Y that turns +X onto the desk's long side
        public double[] SizeM;           // copied from DeskInfo
    }

    /// <summary>room.json (glTF frame) to Unity's frame, and speakable checks of the scan's scale.</summary>
    public static class RoomFrame
    {
        /// <summary>(x, y, z) -> (-x, y, z), as glTFast does on import. Returns a new array.</summary>
        public static double[] GltfToUnity(double[] p)
        {
            if (p == null) throw new ArgumentNullException(nameof(p));
            if (p.Length != 3) throw new ArgumentException("expected a point of length 3", nameof(p));
            return new[] { -p[0], p[1], p[2] };
        }

        /// <summary>
        /// The desk's yaw in Unity's frame.
        /// glTF yaw y (right-handed, about +Y) turns +X onto (cos y, 0, -sin y). Negating X for Unity gives the
        /// long side (-cos y, 0, -sin y). Unity's Quaternion.Euler(0, θ, 0) turns +X onto (cos θ, 0, -sin θ),
        /// and cos(180 - y) = -cos y, sin(180 - y) = sin y, so θ = 180 - y. A rectangle's long side has no
        /// direction (θ and θ + 180 describe the same desk), so θ is reduced to [0, 180): 0 -> 0, 30 -> 150.
        /// </summary>
        public static double YawGltfToUnity(double yawDeg)
        {
            double theta = (180.0 - yawDeg) % 180.0;
            if (theta < 0) theta += 180.0;
            if (theta >= 180.0) theta -= 180.0;
            return theta;
        }

        /// <summary>The desk-top pose in Unity's frame, or null when the scan found no desk.</summary>
        public static DeskAnchor Anchor(RoomInfo room)
        {
            if (room == null || room.Desk == null) return null;
            var desk = room.Desk;
            var position = GltfToUnity(desk.CenterM);
            position[1] = desk.HeightM;
            return new DeskAnchor
            {
                PositionUnity = position,
                YawUnityDeg = YawGltfToUnity(desk.YawDeg),
                SizeM = (double[])desk.SizeM.Clone(),
            };
        }

        /// <summary>Speakable sentences when the scan's scale looks wrong (empty when nothing is), followed by
        /// room.json's own warnings unchanged.</summary>
        public static IReadOnlyList<string> ScaleWarnings(RoomInfo room, double typicalDeskM = 0.74, double tolerance = 0.06)
        {
            var result = new List<string>();
            if (room == null) return result.AsReadOnly();

            if (room.ScaledFrom == "ceiling")
            {
                double? desk = room.CheckDeskHeightM ?? (room.Desk == null ? (double?)null : room.Desk.HeightM);
                if (desk.HasValue && desk.Value > 0 && Math.Abs(desk.Value - typicalDeskM) > tolerance)
                {
                    double percent = Math.Round(Math.Abs(typicalDeskM / desk.Value - 1) * 100, MidpointRounding.AwayFromZero);
                    result.Add("The desk comes out at " + Metres(desk.Value) + " m; desks are usually about "
                               + Metres(typicalDeskM) + " m, so the scale may be off by "
                               + percent.ToString("0", CultureInfo.InvariantCulture)
                               + "%. Measure the desk and re-fuse with --desk.");
                }
            }
            else if (room.ScaledFrom == "desk")
            {
                double? ceiling = room.CheckCeilingHeightM;
                if (ceiling.HasValue && (ceiling.Value < 2.1 || ceiling.Value > 4.0))
                    result.Add("The ceiling comes out at " + Metres(ceiling.Value)
                               + " m, which is unusual; check the desk height you gave.");
            }

            if (room.Warnings != null) result.AddRange(room.Warnings);
            return result.AsReadOnly();
        }

        static string Metres(double m)
        {
            return m.ToString("0.00", CultureInfo.InvariantCulture);
        }
    }
}
