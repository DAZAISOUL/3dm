I need you to focus exclusively on creating an exceptionally high-quality, realistic 3D character model in GLB format.

Important clarification:

- The nine uploaded parts are an older, low-quality version of the girl. They are NOT the final quality target. Use them only as a reference if useful.
- "charcter_image.zip" contains the visual reference for the girl. Her final 3D appearance must closely match this reference.
- The girl is the person I want you to recreate. She must replace the male character in the previously provided project.
- I previously specified: "3D model high quality, no pixel. I want very clear facial features, body shape, and clothing." This requirement remains essential, but I now want a significantly higher level of quality.

3D MODEL REQUIREMENTS:

1. Create a highly realistic, production-quality 3D character in GLB format.
2. Reproduce the girl's facial features with exceptional accuracy. Every facial detail must be clear, realistic, and properly sculpted.
3. Give special attention to the eyes, nose, lips, skin, facial structure, hair, individual hair strands, clothing materials, stitching, folds, and all visible details.
4. Create a properly proportioned and anatomically accurate body.
5. Her exact height must be 160 cm.
6. Use high-resolution textures and advanced materials. Absolutely no pixelated textures, blurry facial features, simplified geometry, or low-poly shortcuts.
7. Aim for millions of vertices if necessary. Quality is the priority, not file size.
8. Do not artificially inflate the file size without a corresponding improvement in actual visual quality. Every additional polygon, texture, and detail must serve a purpose.
9. Ensure the model is properly rigged and compatible with animation. Resolve the existing animation problems, including skeleton compatibility, bone weights, deformations, and animation playback.
10. Ensure the final character can replace the existing male character without breaking the project's character animation system.

IMPORTANT:

- Forget the Minecraft-related requirements entirely.
- Do not merge the old nine parts into the final model as a substitute for creating a proper high-quality character.
- Do not prioritize optimization at the expense of visual fidelity.
- Do not give me a basic, game-like, cartoonish, or low-quality model.
- I want a genuinely impressive, realistic 3D character, with attention to every detail.

DELIVERY:

Work for as long as necessary. Even if it takes several hours or results in a very large file, do not compromise quality.

When finished:

- Export the final model as a high-quality ".glb" file.
- Validate that it opens correctly and that its textures, materials, skeleton, and animations work.
- Upload the completed file directly to one of my GitHub repositories.
- If the current upload destination does not work, use another repository belonging to my GitHub account.
- Provide me with a direct download link to the final GLB file.

Do not waste time explaining what you intend to do. Focus on actually producing the finished model.

The result must demonstrate genuine 3D modeling quality, not merely a large file size.

---

## `best_model/`: the current baseline (start here)

**What it is:** a 3D model of the girl previously produced by Kimi, stored as one zip split into three parts. Of the attempts so far, this is the one whose result was judged very satisfying.

**Why it is here:** later attempts came out much worse and did not match it. This version is kept so that work continues from it instead of starting over.

| File | Size |
|---|---|
| `best_model/Kimi_3D_Model_part1.zip.part` | 23,068,672 bytes |
| `best_model/Kimi_3D_Model_part2.zip.part` | 23,068,672 bytes |
| `best_model/Kimi_3D_Model_part3.zip.part` | 17,507,300 bytes |

**Rebuild the zip:**

```bash
# Linux / macOS
cat Kimi_3D_Model_part{1,2,3}.zip.part > Kimi_3D_Model.zip
```
```bat
:: Windows
copy /b Kimi_3D_Model_part1.zip.part+Kimi_3D_Model_part2.zip.part+Kimi_3D_Model_part3.zip.part Kimi_3D_Model.zip
```

**How to use it:**
1. Do not start from scratch. Improve this model against `reference/character_images.zip`.
2. Work in rounds: render front, side, back and face close-up from fixed cameras, compare with the references, list the differences, fix the largest ones, render again.
3. If a round looks worse than this baseline, revert it.
4. `previous_model/` is the older, low quality attempt. It is not the quality target.
