using System.Linq;
using UnityEngine;

namespace OpenNeuro.SceneGlue
{
    /// <summary>
    /// Once the brain has loaded: turn it (yaw only) so its front faces `faceTowards`, then move it so its
    /// lowest point sits `plinthHeight` above `deskAnchor`, centred on it. Scale stays 1 (life size).
    /// Put this on the same GameObject as BrainLoader. Later, DeskAnchor comes from room.json's desk.
    /// </summary>
    [RequireComponent(typeof(BrainLoader))]
    public class BrainPlacer : MonoBehaviour
    {
        [Tooltip("Empty GameObject on the desk top, where the brain should sit")]
        public Transform deskAnchor;

        [Tooltip("Optional: the chair or viewer the brain should face. Empty: use Extra Yaw only.")]
        public Transform faceTowards;

        [Tooltip("Gap between the desk top and the brain's lowest point, in metres")]
        public float plinthHeight = 0.02f;

        [Tooltip("Extra turn about the vertical axis, in degrees")]
        public float extraYaw;

        BrainLoader brain;

        void Awake()
        {
            brain = GetComponent<BrainLoader>();
            brain.Loaded += Place;   // in Awake, so this runs before SceneController frames the brain
        }

        void OnDestroy()
        {
            if (brain != null) brain.Loaded -= Place;
        }

        [ContextMenu("Place")]
        public void Place()
        {
            if (deskAnchor == null)
            {
                Debug.LogWarning("BrainPlacer: no Desk Anchor set", this);
                return;
            }
            var t = transform;
            t.localScale = Vector3.one;
            var turn = Quaternion.Euler(0f, extraYaw, 0f);
            if (faceTowards != null)
            {
                var d = faceTowards.position - deskAnchor.position;
                d.y = 0f;
                if (d.sqrMagnitude > 1e-6f) turn = Quaternion.LookRotation(d.normalized, Vector3.up) * turn;
            }
            t.rotation = turn;   // the brain's anterior is its local +Z
            t.position = deskAnchor.position;

            if (!BrainBounds.TryGet(brain.Parts.Values.Select(p => p.Root), out var b)) return;
            var a = deskAnchor.position;
            t.position += new Vector3(a.x - b.center.x, a.y + plinthHeight - b.min.y, a.z - b.center.z);
            Debug.Log($"BrainPlacer: brain is {b.size.x:0.000} × {b.size.y:0.000} × {b.size.z:0.000} m, on {deskAnchor.name}", this);
        }
    }
}
