using System.Globalization;
using UnityEngine;
using UnityEngine.InputSystem;

namespace OpenNeuro.SceneGlue
{
    /// <summary>
    /// A small on-screen panel that drives SceneController from the keyboard, the stand-in for the voice
    /// agent: type a target, Enter highlights it, Esc resets, F1 hides the panel.
    /// </summary>
    public class ScenePanel : MonoBehaviour
    {
        public SceneController scene;
        public bool visible = true;

        string target = "left hippocampus";
        string opacity = "0.3";
        string status = "Loading…";
        readonly Rect rect = new Rect(10, 10, 340, 175);
        GUIStyle wrap;

        void OnEnable()
        {
            if (scene == null) scene = FindAnyObjectByType<SceneController>();
            if (scene != null) scene.Said += OnSaid;
        }

        void OnDisable()
        {
            if (scene != null) scene.Said -= OnSaid;
            OrbitCamera.IgnoreRect = Rect.zero;
        }

        void OnSaid(string message) { status = message; }

        void Update()
        {
            var kb = Keyboard.current;
            if (kb != null && kb.f1Key.wasPressedThisFrame) visible = !visible;
            OrbitCamera.IgnoreRect = visible ? rect : Rect.zero;
        }

        void OnGUI()
        {
            if (!visible || scene == null) return;
            var e = Event.current;
            if (e.type == EventType.KeyDown)
            {
                if ((e.keyCode == KeyCode.Return || e.keyCode == KeyCode.KeypadEnter) && GUI.GetNameOfFocusedControl() == "target")
                {
                    scene.Highlight(target);
                    e.Use();
                }
                else if (e.keyCode == KeyCode.Escape)
                {
                    scene.ResetView();
                    e.Use();
                }
            }
            if (wrap == null) wrap = new GUIStyle(GUI.skin.label) { wordWrap = true };

            GUILayout.BeginArea(rect, GUI.skin.box);
            GUILayout.Label("Target · Enter highlight · Esc reset · F1 hide");
            GUI.SetNextControlName("target");
            target = GUILayout.TextField(target);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Highlight")) scene.Highlight(target);
            if (GUILayout.Button("Isolate")) scene.Isolate(target);
            if (GUILayout.Button("Show")) scene.Show(target);
            if (GUILayout.Button("Hide")) scene.Hide(target);
            GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal();
            GUILayout.Label("Opacity", GUILayout.Width(52));
            opacity = GUILayout.TextField(opacity, GUILayout.Width(44));
            if (GUILayout.Button("Set"))
            {
                if (float.TryParse(opacity, NumberStyles.Float, CultureInfo.InvariantCulture, out var a)) scene.SetOpacity(target, a);
                else status = "Opacity is a number from 0 to 1.";
            }
            if (GUILayout.Button("Reset")) scene.ResetView();
            GUILayout.EndHorizontal();
            GUILayout.Label(status, wrap);
            GUILayout.EndArea();
        }
    }
}
