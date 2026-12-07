using System;
using System.Collections.Generic;
using System.IO;
using Newtonsoft.Json.Linq;

namespace OpenNeuro.Core.Planning
{
    /// <summary>
    /// A volume folder written by export_volume.py: volume.json plus labels.bin and ventricle_dist.bin
    /// (uint16, little-endian, x-fastest: voxel (i, j, k) is element i + nx * (j + ny * k)).
    /// VoxelToGltf maps voxel indices to the glTF scene frame of manifest.json (metres, origin.json subtracted).
    /// </summary>
    public sealed class VolumeData
    {
        public int[] Shape;
        public double[,] VoxelToGltf;
        public double[,] GltfToVoxel;
        public IReadOnlyDictionary<int, string> Labels;
        public ISet<int> VentricleLabels;
        public double DistanceScaleMm;

        ushort[] labels;
        ushort[] distance;

        public static VolumeData Load(string folder)
        {
            var meta = JObject.Parse(File.ReadAllText(Path.Combine(folder, "volume.json")));
            var shape = meta["shape"].ToObject<int[]>();
            if (shape.Length != 3) throw new FormatException("volume.json: shape must have 3 entries");
            int count = checked(shape[0] * shape[1] * shape[2]);

            var names = new Dictionary<int, string>();
            foreach (var p in ((JObject)meta["labels"]).Properties())
                names[int.Parse(p.Name, System.Globalization.CultureInfo.InvariantCulture)] = (string)p.Value;

            var toGltf = Matrix(meta["voxel_to_gltf"]);
            return new VolumeData
            {
                Shape = shape,
                VoxelToGltf = toGltf,
                GltfToVoxel = Invert(toGltf),
                Labels = names,
                VentricleLabels = new HashSet<int>(meta["ventricle_labels"].ToObject<int[]>()),
                DistanceScaleMm = (double)meta["distance_scale_mm"],
                labels = ReadUInt16(Path.Combine(folder, (string)meta["labels_file"]), count),
                distance = ReadUInt16(Path.Combine(folder, (string)meta["distance_file"]), count),
            };
        }

        public ushort LabelAt(int i, int j, int k)
        {
            return labels[i + Shape[0] * (j + Shape[1] * k)];
        }

        public double DistanceMmAt(int i, int j, int k)
        {
            return distance[i + Shape[0] * (j + Shape[1] * k)] * DistanceScaleMm;
        }

        static ushort[] ReadUInt16(string path, int count)
        {
            var bytes = File.ReadAllBytes(path);
            if (bytes.Length != 2 * count)
                throw new FormatException(Path.GetFileName(path) + ": expected " + (2 * count) + " bytes, got " + bytes.Length);
            var values = new ushort[count];
            for (int n = 0; n < count; n++)
                values[n] = (ushort)(bytes[2 * n] | (bytes[2 * n + 1] << 8));  // little-endian on any platform
            return values;
        }

        static double[,] Matrix(JToken token)
        {
            var m = new double[4, 4];
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    m[r, c] = (double)token[r][c];
            return m;
        }

        /// <summary>4x4 inverse by Gauss-Jordan elimination with partial pivoting.</summary>
        public static double[,] Invert(double[,] m)
        {
            var a = new double[4, 8];
            for (int r = 0; r < 4; r++)
            {
                for (int c = 0; c < 4; c++) a[r, c] = m[r, c];
                a[r, 4 + r] = 1.0;
            }
            for (int col = 0; col < 4; col++)
            {
                int pivot = col;
                for (int r = col + 1; r < 4; r++)
                    if (Math.Abs(a[r, col]) > Math.Abs(a[pivot, col])) pivot = r;
                if (a[pivot, col] == 0.0) throw new ArgumentException("matrix is singular");
                if (pivot != col)
                    for (int c = 0; c < 8; c++) { double t = a[col, c]; a[col, c] = a[pivot, c]; a[pivot, c] = t; }
                double inv = 1.0 / a[col, col];
                for (int c = 0; c < 8; c++) a[col, c] *= inv;
                for (int r = 0; r < 4; r++)
                {
                    if (r == col || a[r, col] == 0.0) continue;
                    double f = a[r, col];
                    for (int c = 0; c < 8; c++) a[r, c] -= f * a[col, c];
                }
            }
            var result = new double[4, 4];
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    result[r, c] = a[r, 4 + c];
            return result;
        }
    }
}
