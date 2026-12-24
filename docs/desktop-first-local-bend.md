# First local bend in the desktop editor

This prototype supports a standalone static Mesh with exactly one existing Rotate or supported Scale modifier. It does not add a joint to a character. Existing local bends still use the existing move and clear workflows.

1. Select the mesh and choose **Add local bend…** in the inspector.
2. Pick a visible point on the selected mesh in the rendered view. Another object in front of the mesh blocks the pick.
3. Choose an axis and enter the radius in meters and signed angle in degrees. The editor does not fill in these values for you.
4. When the filled form has been presented, separately click **Add bend** or press **F10** on its own. An invalid, stale or effectless draft does not change the scene.
5. Use the ordinary Undo/Redo actions for the edit. To keep it on disk, save explicitly.

The action is offered only when the Linux desktop detects the supported X11 input path. It is not enabled on Windows or on unrecognized backends. The automated acceptance uses rendered CPU scenes and recorded-input fixtures without a window; it does not replace a live X11 input check.
