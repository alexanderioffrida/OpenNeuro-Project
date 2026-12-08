using UnityEngine;
using UnityEngine.InputSystem;

namespace OpenNeuro.SceneGlue
{
    /// <summary>
    /// Orbits a pivot: left-drag (outside the panel) or right-drag to turn, scroll to zoom.
    /// <see cref="FocusOn"/> glides the pivot and distance so a bounds fills the view.
    /// Starts from wherever the camera is placed in the scene.
    /// </summary>
    [RequireComponent(typeof(Camera))]
    public class OrbitCamera : MonoBehaviour
    {
        public float distance = 0.6f;
        public float minDistance = 0.05f;
        public float maxDistance = 6f;
        [Tooltip("Seconds to glide to a new focus")]
        public float smoothTime = 0.35f;
        [Tooltip("Degrees per pixel of drag")]
        public float orbitSpeed = 0.25f;
        [Tooltip("Fraction of the distance per scroll step")]
        public float zoomStep = 0.1f;
        [Tooltip("How much room to leave around a focused bounds")]
        public float padding = 1.25f;

        /// <summary>Screen rect (GUI coordinates, origin top-left) where drags belong to the UI, not the camera.</summary>
        public static Rect IgnoreRect;

        Camera cam;
        float yaw, pitch;
        Vector3 pivot, pivotGoal, pivotVelocity;
        float distanceGoal, distanceVelocity;
        bool dragging;

        void Awake()
        {
            cam = GetComponent<Camera>();
            var e = transform.eulerAngles;
            yaw = e.y;
            pitch = e.x > 180f ? e.x - 360f : e.x;
            pivot = pivotGoal = transform.position + transform.forward * distance;
            distanceGoal = distance;
        }

        public void FocusOn(Bounds b)
        {
            pivotGoal = b.center;
            float radius = Mathf.Max(b.extents.magnitude, 0.005f);
            float halfFov = 0.5f * Mathf.Min(cam.fieldOfView, Camera.VerticalToHorizontalFieldOfView(cam.fieldOfView, cam.aspect)) * Mathf.Deg2Rad;
            distanceGoal = Mathf.Clamp(padding * radius / Mathf.Sin(halfFov), minDistance, maxDistance);
        }

        void LateUpdate()
        {
            var mouse = Mouse.current;
            if (mouse != null)
            {
                var pos = mouse.position.ReadValue();
                var guiPos = new Vector2(pos.x, Screen.height - pos.y);
                if (mouse.leftButton.wasPressedThisFrame) dragging = !IgnoreRect.Contains(guiPos);
                if (!mouse.leftButton.isPressed) dragging = false;
                if (dragging || mouse.rightButton.isPressed)
                {
                    var d = mouse.delta.ReadValue();
                    yaw += d.x * orbitSpeed;
                    pitch = Mathf.Clamp(pitch - d.y * orbitSpeed, -85f, 85f);
                }
                float scroll = mouse.scroll.ReadValue().y;
                if (scroll != 0f && !IgnoreRect.Contains(guiPos))
                    distanceGoal = Mathf.Clamp(distanceGoal * (1f - Mathf.Sign(scroll) * zoomStep), minDistance, maxDistance);
            }

            pivot = Vector3.SmoothDamp(pivot, pivotGoal, ref pivotVelocity, smoothTime);
            distance = Mathf.SmoothDamp(distance, distanceGoal, ref distanceVelocity, smoothTime);
            var rotation = Quaternion.Euler(pitch, yaw, 0f);
            transform.SetPositionAndRotation(pivot - rotation * Vector3.forward * distance, rotation);
            cam.nearClipPlane = Mathf.Clamp(distance * 0.02f, 0.002f, 0.1f);
        }
    }
}
