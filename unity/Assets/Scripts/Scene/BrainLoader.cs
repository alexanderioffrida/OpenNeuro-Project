using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using GLTFast;
using OpenNeuro.Core.Brain;
using UnityEngine;

namespace OpenNeuro.SceneGlue
{
    /// <summary>One structure in the scene: its manifest entry, its GameObject and its own material.</summary>
    public sealed class BrainPart
    {
        public StructureInfo Info;
        public GameObject Root;
        public Renderer[] Renderers;
        public Material Material;
        public Color BaseColor;
    }

    /// <summary>
    /// Loads StreamingAssets/meshes/&lt;folder&gt;/manifest.json and one GLB per structure (copied there by
    /// `python sync_unity.py meshes/&lt;folder&gt;`), at scale 1 (1 unit = 1 m), under this object as
    /// Brain/&lt;group&gt;/&lt;structure&gt;. glTFast negates X on import, so Unity +X = patient right.
    /// Each structure gets its own URP Lit material in its manifest colour.
    /// </summary>
    public class BrainLoader : MonoBehaviour
    {
        [Tooltip("Folder under StreamingAssets/meshes, written by sync_unity.py")]
        public string folder = "sub-01_brain";

        [Tooltip("Optional URP Lit material copied for each structure. Empty: one is made from the URP Lit shader.")]
        public Material baseMaterial;

        public IReadOnlyList<StructureInfo> Structures { get; private set; }
        public IReadOnlyDictionary<string, BrainPart> Parts { get { return parts; } }
        public bool IsLoaded { get; private set; }

        /// <summary>Raised once every GLB is in. Handlers run in subscription order: BrainPlacer subscribes
        /// in Awake so the brain is on the desk before SceneController (Start) frames it.</summary>
        public event Action Loaded;

        readonly Dictionary<string, BrainPart> parts = new Dictionary<string, BrainPart>();
        readonly List<GltfImport> imports = new List<GltfImport>();

        async void Start()
        {
            try
            {
                await Load();
            }
            catch (Exception e)
            {
                Debug.LogException(e, this);
            }
        }

        async Task Load()
        {
            string dir = Path.Combine(Application.streamingAssetsPath, "meshes", folder);
            string manifestPath = Path.Combine(dir, "manifest.json");
            if (!File.Exists(manifestPath))
            {
                Debug.LogError($"BrainLoader: {manifestPath} not found. Run `python sync_unity.py meshes/{folder}` from the repo root.", this);
                return;
            }
            Structures = Manifest.Parse(File.ReadAllText(manifestPath));
            var groups = new Dictionary<string, Transform>();
            int failed = 0;
            foreach (var s in Structures)
            {
                string path = Path.Combine(dir, s.Name + ".glb");
                var root = new GameObject(s.Name);
                root.transform.SetParent(GroupTransform(groups, s.Group ?? "other"), false);

                var gltf = new GltfImport();
                imports.Add(gltf);
                bool ok = File.Exists(path)
                    && await gltf.LoadGltfBinary(File.ReadAllBytes(path), new Uri(path))
                    && await gltf.InstantiateMainSceneAsync(root.transform);
                if (!ok)
                {
                    failed++;
                    Debug.LogWarning($"BrainLoader: could not load {path}", this);
                    continue;
                }

                var color = (Color)new Color32(s.Color[0], s.Color[1], s.Color[2], 255);
                var material = BrainMaterials.Create(baseMaterial, color);
                material.name = s.Name;
                var renderers = root.GetComponentsInChildren<Renderer>();
                foreach (var r in renderers) r.sharedMaterial = material;
                parts[s.Name] = new BrainPart { Info = s, Root = root, Renderers = renderers, Material = material, BaseColor = color };
            }
            IsLoaded = true;
            Debug.Log($"BrainLoader: {parts.Count} structures from {dir}" + (failed > 0 ? $", {failed} failed" : ""), this);
            Loaded?.Invoke();
        }

        Transform GroupTransform(Dictionary<string, Transform> groups, string group)
        {
            if (!groups.TryGetValue(group, out var t))
            {
                t = new GameObject(group).transform;
                t.SetParent(transform, false);
                groups[group] = t;
            }
            return t;
        }

        void OnDestroy()
        {
            foreach (var p in parts.Values)
                if (p.Material != null) Destroy(p.Material);
            foreach (var g in imports) g.Dispose();
        }
    }
}
