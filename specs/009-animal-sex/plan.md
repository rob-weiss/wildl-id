# Plan

## Storage

| Value | File | Column |
|-------|------|--------|
| Automatic | `labels/image_metadata.csv` | `sex` |
| Human | `labels/human_labels.csv` | `manual_sex` |

Effective sex is `manual_sex` when set. Otherwise it is `sex` if the effective
species is roe deer, else `unknown`. A human `unknown` counts as reviewed.
Files without the new columns remain valid.

## Review

The Unseen queue also holds images whose automatic roe deer sex is unreviewed.
Accept keeps the human species label and confirms the sex. The keys `,`, `.`
and `-` set male, female and unknown.

## Display

The sex follows the species label in thumbnail and large-view captions. The
gallery label editor has a sex selector.

## Pilot

Views of the primary box for about 100 human-labelled roe deer images, spread
over months, cameras, day and night, one image per visit.
