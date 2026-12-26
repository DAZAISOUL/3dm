# Task for Kimi AI: photorealistic 3D character (GLB)

Your only job is to build **one very high quality, photorealistic 3D model** of the woman in the reference images, delivered as `.glb`.

## Files
| Path | What it is |
|---|---|
| `reference/character_images.zip` | **The source of truth.** Face, hair, body shape and clothing must match these. |
| `previous_model/Project_Paradise_part_01..09.zip` | An older, low quality attempt at the same character. Use it only if it helps, and improve far beyond it. |

## Requirements
- Format: GLB (glTF 2.0), Y-up, metres, origin between the feet.
- Height: **exactly 160 cm**.
- Pose: neutral A-pose, feet flat.
- Likeness: face, proportions and outfit must be clearly the same person as in the references. Fully clothed, as shown.
- Geometry: millions of vertices where they add real detail (face, eyes, lips, ears, hands, cloth folds, seams). No blocky, pixelated or melted surfaces.
- Hair: real strand detail (strand geometry or dense layered hair cards), not a solid helmet.
- Materials: PBR (base colour, normal, roughness, metallic, occlusion), 4K minimum, 8K for face and skin if the source supports it. Skin pores, fabric weave, separate eye, teeth and lash geometry.
- File size: large is fine (even 1 GB) **only if it buys visible quality**. No subdivision padding or duplicated data.

## Delivery
- GitHub blocks files over 100 MB in a normal commit. Publish a larger GLB as a **GitHub Release** asset (up to 2 GB) and give the direct download link.
- Include front, side, back and face close-up renders of the final GLB so it can be checked against the references.
- If a detail cannot be seen in the references, say so instead of claiming it matches.
