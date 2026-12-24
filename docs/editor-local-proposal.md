# Local material review in the editor

1. In the regular `window` editor, select a visible row for a plain, untextured
   box or sphere. The editor must be showing its static authored scene.
2. Press **F3** or click **Propose / F3** to review one local roughness value.
   The card shows the object ID and before/after values. It suggests 0.75, or
   0.35 when the current value is already exactly 0.75.
3. Press **F6** or **Enter**, or click **Apply / F6** to apply that one edit.
   **Esc** or **Reject / Esc** discards the proposal. **Ctrl+Z** and **Ctrl+Y**
   remain ordinary Undo and Redo.

Opening or rejecting a proposal does not change the scene, disk, or undo/redo
history. Applying modifies only that roughness field and adds one undo entry
in the editor; saving is still a separate action. A document edit, Undo/Redo,
a different selection, or a replaced viewport preview can make a proposal
stale. A stale proposal cannot apply; press F3 to make a new one. An active
numeric draft must be applied or cancelled separately.

This is an offline deterministic suggestion, not an AI or MCP request. It
does not inspect occlusion or evaluate appearance, and does not apply to
character previews, live terrain, imported mesh geometry, or textured objects.
