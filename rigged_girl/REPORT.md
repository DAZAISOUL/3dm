# Rigged girl, 160 cm: build report

Source: the Kimi model (`model.glb`, 907,021 vertices, 1,498,640 triangles, three 4096x4096 PBR textures, kept unchanged).
Output: `girl_rigged_160cm.glb` (107 MB, split in parts, see below). Y-up, metres, faces +Z, character's left is +X, origin between the feet.

Rebuild: `cat girl_rigged_160cm.glb.part* > girl_rigged_160cm.glb` then compare with `SHA256.txt`.

## PASS (checked by `pipeline/verify.py`, an independent glTF reader, and `floorcheck.py`)
- Height exactly 1.600 m, feet on y=0, geometry and textures unchanged.
- 89 bones: Root, Hips, Spine, Spine1, Spine2, Neck, Head, shoulders, arms, forearms, hands, 5 fingers x 3 bones per hand, legs, feet, toe bases, and 12 hair chains x 3 bones (`hair_<lock>_<i>`).
- Skin weights: 4 influences max per vertex, sum to 1, smoothed over the mesh. Tested in arms up, deep knee bend, hip split and fist poses.
- 8 clips: idle, walk (loop), run (loop), jump, turn (180 degrees in 5 steps), sit_down, stand_up, wave. 30 fps.
- Loops close exactly (idle, walk, run, wave: 0.000 mm between first and last frame).
- No vertex below the floor in any frame of any clip. Walk and run are in place (feet are planted for the speed in the clip name's stride: walk 0.68 m/s, run 2.4 m/s), so move the root at that speed and nothing slides.
- The animation in the GLB, evaluated with glTF rules, matches the pipeline's own skinning (max error 0.000 mm).
- Hair spring bones: `springbones.js` (three.js) matches the bone names and collider bones. Not run (see below).

## FAIL / NOT DONE
- **Separate meshes: FAIL.** The source is one fused surface (1 connected component): body, hair, corset, boots, bracelets and necklace cannot move independently. Hair is only skinned to hair bones.
- **Face: FAIL.** Eyes, teeth and tongue are not separate geometry, so there are no eye or jaw bones, no shape keys, no blinking.
- **IK/FK control rig: FAIL.** The skeleton is a plain joint hierarchy. IK was used to generate the leg motion and is baked into the clips.
- **Hair physics: untested.** three.js is not available in this environment. Only syntax was checked.
- **.blend and .fbx: FAIL.** No Blender or FBX tool is available here. Only .glb was produced.
- **Likeness: not matched to the reference.** The model has shoulder-length hair and no hooded veil or trains, unlike the reference image.
- **Known deformation limits:** a residual stretch at the armpit with arms fully raised; finger bones are placed from a fixed layout, so individual finger weights are approximate; in the sitting pose the hands touch the thighs slightly. Facial features follow the head only.
- **Thighs touch** at the top, so extreme leg crossing will clip.

## Update: baked physics (95 bones)
- 6 soft-tissue bones added (`soft_bust_L/R`, `soft_glute_L/R`, `soft_thigh_L/R`), translation-driven, blended into the skin weights (`pipeline/soft.py`).
- Hair chains (36 bones) and soft bones are simulated in `pipeline/phys.py` (spring-damper, offsets clamped 25-40 mm, hair cone 40 deg) and baked into all 8 clips as keyframes, so any glTF viewer plays them with no runtime code.
- Loop clips: last frame forced equal to first (small residual snap possible). Not tested: hair/body collision (hair can pass through shoulders), behaviour in Blender/Unity import (not checked).
- verify.py on the new GLB: all PASS.

## Update 2: jelly layer (249 bones)
- Replaced the 6 soft bones with 160 surface-sampled jelly bones (torso, bust, glutes, thighs, calves above the boots, upper arms; `pipeline/soft2.py`). Each is a damped spring (2.1-3.0 Hz, damping ratio 0.09-0.12) coupled to its 5 neighbours (waves travel through the flesh), displacement field smoothed, offsets clamped to 25-50 mm, faded out near joints.
- Skin weights in the jelly area: 2 soft bones + their 2 rigid parents, same for every layer at a spot.
- Baked into all 8 clips (idle is almost still: no motion to excite it). verify.py: all PASS.
- Preview renderer had gaps in stretched skin; fixed with adaptive splat size (renderer only, not the model).
- Not tested: Blender/Unity import; very strong stretch can still look odd on shell seams of the fused mesh.

## Update 3: stronger gelatin
- Jelly springs lowered to 1.9-2.7 Hz with damping ratio 0.07-0.10 (rings for about a second after a stop), output gain 1.2, offsets up to 35-80 mm, neighbour coupling 4 Hz plus neighbour velocity damping (the first version kept ringing forever in idle: fixed, idle now 1.7 mm).
- New clip `jelly_test` (squat-bounces, hard stop, hip shimmy, stillness) in the GLB, 9 animations. verify.py: all PASS.
- Strong shimmy still shows small seam cracks in the software preview; not checked in a real viewer.

## Update 4: cracks
- The "cracks" were two different things. (a) In the old software preview: gaps between splatted points where skin stretches. Replaced the preview by a real WebGL rasteriser with the actual texture (`pipeline/gl/`): no holes. (b) In the model itself: skin shells peeled apart at jelly amplitudes because jelly eligibility depended on each vertex's own class/weights, so stacked layers (skin, cloth, speckle shells) got different offsets at the same spot. Eligibility is now position-only (neighbour-averaged), so all layers move together. Jelly offsets reduced to 30-60 mm.
- Not fixed (exists in the original Kimi mesh, also with jelly off): fine dark speckles on the upper chest/clavicle. They are fragments of other overlapping shells (cloth/hair layers) poking through the skin; the mesh is one fused component so they cannot be separated here. Fix = regenerate with separated layers.
- verify.py: all PASS.

## Update 5: jelly no longer pinned at the limit
- In big motions (jump) most jelly bones sat at the hard clamp, so the flesh was shifted but static. Now: spring 2.6-3.3 Hz, tanh soft saturation (30-70 mm) instead of a hard clamp. Jump: per-bone offset varies 13.6 mm (std) over the clip instead of being constant. verify.py all PASS.

## Update 6: whole-body jelly with travelling waves (609 bones)
- 520 jelly bones (`pipeline/soft3.py`) cover everything below the neck except hands and boots: torso, bust, hips, thighs, upper arms, forearms (47% of the mesh). JOINTS_0 is now UNSIGNED_SHORT (609 joints). Stacked layers share the same jelly, so skin and cloth cannot peel apart.
- Waves: each bone is a damped spring in its anchor frame driven by the delayed acceleration of its anchor (delay = distance from the pelvis / 1.8 m/s, up to 0.27 s) and coupled to 5 neighbours (elastic 7 Hz + viscous), so a kick travels through the body and rings down by damping.
- No abrupt stop: every non-looping clip now continues 2.5 s with the last pose held while the jelly rings down (jump: mean offset 42 mm -> 1 mm smoothly). Loops glide into frame 0 over the last 12 frames (0.000 mm loop error).
- Preview renderer export used uint8 joint ids and exploded the mesh at >255 bones: fixed (uint16).
- verify.py: all PASS. Not tested in Blender/Unity. GLB is now 119 MB.
