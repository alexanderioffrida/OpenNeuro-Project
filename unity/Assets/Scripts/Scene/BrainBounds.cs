using System.Collections.Generic;
using UnityEngine;

namespace OpenNeuro.SceneGlue
{
    /// <summary>World-space bounds from mesh data, so they are right even for renderers that are switched off.</summary>
    public static class BrainBounds
    {
        public static bool TryGet(IEnumerable<GameObject> roots, out Bounds bounds)
        {
            bounds = default;
            bool any = false;
            foreach (var root in roots)
            {
                if (root == null) continue;
                foreach (var mf in root.GetComponentsInChildren<MeshFilter>(true))
                {
                    if (mf.sharedMesh == null) continue;
                    var b = mf.sharedMesh.bounds;
                    var m = mf.transform.localToWorldMatrix;
                    for (int i = 0; i < 8; i++)
                    {
                        var corner = b.center + Vector3.Scale(b.extents, new Vector3(
                            (i & 1) == 0 ? -1 : 1, (i & 2) == 0 ? -1 : 1, (i & 4) == 0 ? -1 : 1));
                        var p = m.MultiplyPoint3x4(corner);
                        if (any) bounds.Encapsulate(p);
                        else { bounds = new Bounds(p, Vector3.zero); any = true; }
                    }
                }
            }
            return any;
        }
    }
}
