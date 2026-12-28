# Task: one more view of a character, from a low angle

You are the character artist for a FlatOut 2 graphics mod. For every driver there are already pictures of the head from the
front, the side, three quarters and the back. What none of them shows is the underside of the chin and jaw and the neck.
That is what this picture is for: a 3D artist needs the shape and the skin of these parts.

Input, all in `<name>/`: `head_front.png`, `head_34.png` (if there), `head_left.png`, `body_front.png`. They are the truth
for face, skin, hair, beard, neck and collar.

Output: `<name>/head_low.png`, made with the image generation tool at the highest quality it has, square.

The picture
- The same head and neck, the head held straight as in `head_front.png` (NOT tilted back, the person looks straight ahead over
  the camera). The camera stands exactly in front of the person, but LOW: it looks up at them at about 40 degrees. So the
  underside of the chin and of the jaw, both jaw corners, the throat and the whole neck down to the collar are fully visible
  in the middle of the picture; the nostrils are seen from below; forehead and hair are shortened.
- The head is not turned: left and right are symmetrical, the chin is in the middle of the picture.
- The neck is bare and free all around: long hair falls behind the shoulders, the collar is open, no necklace, no chain, no
  scarf. The skin of the neck matches that of the face.
- Everything that belongs to the person under the jaw stays: stubble or beard running out on the neck, moles, an Adam's apple.
  Earrings stay.
- Exact likeness: same person, same age, same width of jaw, chin and neck as in the other pictures.
- Photorealistic, sharp. Plain flat mid-grey background (#808080), clearly separated from the figure. No text, no frame.
- Even, soft, shadowless studio light from all sides, ALSO FROM BELOW: the underside of the chin is as bright as the cheeks, no
  dark shadow under the jaw or on the throat, no highlights, no rim light. The picture becomes the texture of the model.
- Long lens look: no perspective distortion.

Look at the result with your image viewer next to the other pictures. If it is a different person, if the head is tilted or
turned, if the underside of the jaw is hidden or dark, make it again (at most 3 tries, keep the best).
Finish by writing `<name>/low.md`: one or two lines on what is still wrong. Only write inside `<name>/`.
