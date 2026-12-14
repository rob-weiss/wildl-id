# Dataset Licence and Provenance

The former combined detection CSV at `labels/labels_MegaDetectorV6_MDV6-yolov10-e_classified/detection_results_MegaDetectorV6_MDV6-yolov10-e_classified.csv`
was released under the [Creative Commons Attribution 4.0 International licence
(CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). It is no longer
present in the current checkout, but remains in Git history.

The current checkout contains separate human-label, image-metadata and model
prediction CSVs under `labels/`. The licence notice has not yet been updated
to identify whether it covers these separate files; confirm their terms with
the project owner before reuse.

Use this attribution when reusing the former combined CSV:

> Rob Weiss, *Wildlife Identification and Analysis camera-trap detections*, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [project repository](https://github.com/rob-weiss/wildl-id). Changes made.

Replace “Changes made” with a short description if you adapt the data. The
licence does not cover third-party software or model weights. Original camera
photographs are not included.

The current files record camera-trap detections and related metadata, including
location IDs, EXIF capture times, species labels, bounding boxes, model
confidence, lighting, and hourly historical Open-Meteo temperature estimates
interpolated to capture times. Human review labels provide corrections to
model predictions.

Without the source photographs, users cannot independently inspect the images behind individual detections. The repository does not provide further collection protocols or site-level provenance.

[Home](index.md)
