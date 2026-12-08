namespace OpenNeuro.Core.Voice
{
    /// <summary>What the voice agent's client tools can do to the scene. Every method returns a short sentence
    /// the agent can say. SceneController implements it in the Unity glue.</summary>
    public interface ISceneActions
    {
        string Highlight(string region);
        string SetOpacity(string target, float alpha);   // alpha 0..1
        string Show(string target);
        string Hide(string target);
        string Isolate(string target);
        string Inflate(float amount);                    // 0..1
        string ResetView();
        string SceneState();                             // one or two sentences: what's visible, faded, highlighted
        string QuizStart(string scope);                  // scope may be null
        string QuizAnswer(string guess);
    }
}
