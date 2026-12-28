# Task: character turnaround sheets for a game model

You are the character artist for a FlatOut 2 graphics mod. The drivers get completely new 3D models that must look like
the people in the menu pictures. This step makes the drawings the 3D model is built and textured from. They have to agree
with each other like photos of ONE real person in ONE outfit, taken at the same moment from different sides.

Input
- `ref/<name>_full_neutral.png`: the person, whole body, flat light. This is the truth for body, clothes, colours, logos.
- `ref/<name>_full_game.png`: the same person in another light and pose (more hints on hair, clothes, expression).
- `ref/<name>_head.png` (not for playerman / playerwoman): close-up, the truth for face and hair.
- `base/male_*.png` or `base/female_*.png`: the game's old model in its T-pose, orthographic, 2.0 m wide frame. It gives
  POSE, FRAMING and PROPORTIONS only (arms straight out to the sides, hands as loose fists with the thumb forward, legs
  parallel and straight, feet forward). Never copy its face, clothes or colours.

Output, in `<name>/`, each a separate PNG made with the image generation tool at the highest quality it has:
1. `body_front.png`  whole body, T-pose, seen exactly from the front
2. `body_back.png`   the same, exactly from behind
3. `body_left.png`   the same, exactly from the side, the nose points to the RIGHT edge like in `base/*_left.png`. NOTE: seen like that,
                     the camera looks at the person's own RIGHT side (the file name is only a name): show the right arm (it points
                     at the camera), the right sleeve, the right trouser leg with their logos, tattoos, pockets, patches
4. `head_front.png`  head and neck down to the collar, exactly from the front, neutral mouth closed, eyes open to the camera
5. `head_left.png`   head and neck, exact profile, nose to the RIGHT edge (so the person's RIGHT ear and right side are seen)
6. `head_back.png`   head and neck from behind
7. `head_34.png`     head and neck, three-quarter view, nose towards the right

Rules
- Photorealistic, like the reference pictures. Sharp. No text, no frame, no ground, no shadow on the ground.
- Plain flat mid-grey background (#808080), clearly separated from the figure.
- Even, soft, shadowless studio light from all sides: NO strong highlights, NO rim light, NO dark side. The pictures become
  the model's texture, and light painted into them would stay visible in the game.
- Long lens / orthographic look: no perspective distortion.
- Whole-body pictures: square, figure centred, whole figure in the frame incl. both hands and the shoes, same scale and same
  position in front/back/side (top of the head and the soles at the same height in all three).
- Exact likeness: same face, age, hair, skin, build. Same clothes with every logo, number, stripe, zip, pocket, belt, tattoo
  in the right place and on the right side of the body (check left/right on the reference: the back view is mirrored!).
  Parts the references don't show (back, sides) are designed so that they fit the outfit; keep them simple and believable.
- Loose things (jacket held in the hand, chains hanging free, a wallet chain) are left out. Necklaces lying on the chest and
  belts stay.
- Hair as in the reference, but as a compact shape without thin flying strands.
- Look at every result with your image viewer next to the references. If the face is a different person, a logo is wrong, the
  arms are not horizontal, or the views disagree, make it again (at most 3 tries per picture, keep the best).
- Use the earlier accepted pictures as references for the next ones (front first, then the others from it).

Finish by writing `<name>/views.md`: one line per picture with its pixel size and anything that is still wrong.
Only write inside `<name>/`. Don't touch other folders.
