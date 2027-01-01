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

## Phase 2

- The gallery and plot filters select by effective sex.
- A statistics chart counts female and male visits per month.
- A training script fits a sex head on the frozen species backbone, using only
  human decisions. It refuses to run below 100 reviewed images per sex.

## Out of scope

Other species and the remaining roe deer. New images stay `unknown`; automatic
prediction waits until a trained head has proven accurate enough.
