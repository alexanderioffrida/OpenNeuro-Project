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

        /// <summary>
        /// Inverse of a 4x4 affine (last row 0 0 0 1) by cofactors. Same formula and operation order as
        /// affine_inverse in trajectory.py, so both produce the same bits and a sample exactly on a voxel
        /// boundary rounds the same way in both.
        /// </summary>
        public static double[,] Invert(double[,] m)
        {
            if (m[3, 0] != 0.0 || m[3, 1] != 0.0 || m[3, 2] != 0.0 || m[3, 3] != 1.0)
                throw new ArgumentException("voxel_to_gltf must be affine (last row 0 0 0 1)");
            var cof = new double[3, 3];
            cof[0, 0] = m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1];
            cof[0, 1] = m[0, 2] * m[2, 1] - m[0, 1] * m[2, 2];
            cof[0, 2] = m[0, 1] * m[1, 2] - m[0, 2] * m[1, 1];
            cof[1, 0] = m[1, 2] * m[2, 0] - m[1, 0] * m[2, 2];
            cof[1, 1] = m[0, 0] * m[2, 2] - m[0, 2] * m[2, 0];
            cof[1, 2] = m[0, 2] * m[1, 0] - m[0, 0] * m[1, 2];
            cof[2, 0] = m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0];
            cof[2, 1] = m[0, 1] * m[2, 0] - m[0, 0] * m[2, 1];
            cof[2, 2] = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0];
            double det = m[0, 0] * cof[0, 0] + m[0, 1] * cof[1, 0] + m[0, 2] * cof[2, 0];
            if (det == 0.0) throw new ArgumentException("voxel_to_gltf is singular");
            var x = new double[3, 3];
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) x[r, c] = cof[r, c] / det;
            // one Newton step, x += x (I - A x), to undo the rounding of cof / det (as in trajectory.py)
            var resid = new double[3, 3];
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++)
                    resid[r, c] = (r == c ? 1.0 : 0.0) - (m[r, 0] * x[0, c] + m[r, 1] * x[1, c] + m[r, 2] * x[2, c]);
            var inv = new double[4, 4];
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++)
                    inv[r, c] = x[r, c] + (x[r, 0] * resid[0, c] + x[r, 1] * resid[1, c] + x[r, 2] * resid[2, c]);
            for (int r = 0; r < 3; r++)
                inv[r, 3] = -(inv[r, 0] * m[0, 3] + inv[r, 1] * m[1, 3] + inv[r, 2] * m[2, 3]);
            inv[3, 3] = 1.0;
            return inv;
        }
    }
}
