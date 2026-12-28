# Task: one more view of a character, turned away, seen half from behind

You are the character artist for a FlatOut 2 graphics mod. For every driver there are already pictures of the head from the
front, the side, three quarters, the back and below. What none of them shows well is the part between the side and the back:
the hair behind the ear, the back of the ear, the hairline running down to the nape, the side of the neck and how the neck
goes into the shoulder and the collar. That is what this picture is for: a 3D artist takes shape and skin from it.

Input, all in `<name>/`: `head_left.png`, `head_back.png`, `head_front.png`, `body_back.png`, `head_low.png`. They are the
truth for hair, ear, skin, neck and collar.

Output: `<name>/head_rear.png`, made with the image generation tool at the highest quality it has, square.

The picture
- The same head, neck and tops of the shoulders, held straight as in `head_left.png`. The camera is at the height of the ears
  and stands half behind the person: exactly between the side view `head_left.png` and the back view `head_back.png` (45
  degrees). `head_left.png` shows the person looking to the right edge; here the person looks to the right and AWAY from the
  camera. So the ear that `head_left.png` shows is seen from behind at an angle, to the right of the middle; only the edge of
  the cheek and the jaw is visible at the right, no eye, no nose, no mouth.
- Same scale and same height in the picture as `head_left.png` and `head_back.png`: crown, ear, hairline at the nape and collar
  lie on the same rows.
- The hair is exactly that of the two pictures: same length, colour, parting, strands and the same line around the ear and at the
  nape. Long hair falls as in `head_back.png` and lies behind the ear if `head_left.png` shows the ear.
- The back of the ear is visible: its edge, the fold where it joins the head, bare skin behind it where the hair leaves it free.
- Neck, nape and shoulder: bare skin runs on without a break down to the collar or the neckline of the clothes of `body_back.png`.
  Same skin colour as the face.
- Exact likeness: same skull, same ear, same neck width. Earrings stay, no necklace unless `head_back.png` shows one.
- Photorealistic, sharp. Plain flat mid-grey background (#808080), clearly separated from the figure. No text, no frame.
- Even, soft, shadowless studio light from all sides: no dark shadow behind the ear, under the hair or under the collar, no
  highlights, no rim light. The picture becomes the texture of the model.
- Long lens look: no perspective distortion.

Look at the result with your image viewer next to `head_left.png` and `head_back.png`. If the head is turned to the other side, if
the face is visible, if the hairline or the ear is a different one, make it again (at most 3 tries, keep the best).
Finish by writing `<name>/rear.md`: one or two lines on what is still wrong. Only write inside `<name>/`.
