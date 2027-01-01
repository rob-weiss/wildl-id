# Animal sex per image

## Requirements

- Each image has one sex, for the animal in the highest-confidence box:
  `male`, `female`, or `unknown`.
- The default for every species is `unknown`.
- Roe deer are judged first. `male` or `female` requires a visible cue:
  antlers or a penis brush (male); an anal tush, or a clearly visible head
  without antlers between May and September (female). Otherwise `unknown`.
- A pilot covers about 100 roe deer images from different visits.
- Images with an automatic `male` or `female` that no human has confirmed
  appear on the review page.
- A human can confirm or change the sex on the review page and in the large
  gallery view. Visitors can only read it.
- Thumbnails and the large view show `male` or `female`, never `unknown`.

## Out of scope

Sex filter, statistics, model training, other species, the remaining roe deer.
New images stay `unknown`; training a local model on reviewed labels is a later
feature.
