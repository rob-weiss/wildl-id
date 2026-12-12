import unittest

from web.sightings_chat import answer_query, parse_question, prepare_answer


class SightingsQueryTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"location_id": "Oak", "image_file": "a.jpg", "class": "fox",
             "manual_label": "", "timestamp_exif": "2026-01-02T10:00:00"},
            {"location_id": "Oak", "image_file": "a.jpg", "class": "fox",
             "manual_label": "", "timestamp_exif": "2026-01-02T10:00:00"},
            {"location_id": "Oak", "image_file": "b.jpg", "class": "fox",
             "manual_label": "hare", "timestamp_exif": "2026-01-03T10:00:00"},
            {"location_id": "Pine", "image_file": "c.jpg", "class": "fox",
             "manual_label": "", "timestamp_exif": "2026-01-04T10:00:00"},
        ]

    def test_latest_uses_manual_labels_and_latest_valid_timestamp(self):
        result = answer_query(self.rows, {"action": "latest", "species": "fox"})
        self.assertIn("2026-01-04", result)
        self.assertIn("Pine", result)

    def test_count_is_unique_images_with_location_filter(self):
        result = answer_query(
            self.rows, {"action": "count", "species": "fox", "location": "Oak"}
        )
        self.assertIn("1 image", result)
        self.assertIn("Oak", result)

    def test_unknown_species_does_not_broaden_query(self):
        with self.assertRaises(ValueError):
            answer_query(self.rows, {"action": "count", "species": "elephant"})

    def test_conflicting_image_labels_are_not_reported_as_verified(self):
        self.rows.append({"location_id": "Pine", "image_file": "c.jpg",
                          "class": "hare", "manual_label": "",
                          "timestamp_exif": "2026-01-04T10:00:00"})
        result = answer_query(self.rows, {"action": "count", "species": "fox"})
        self.assertIn("1 image", result)
        self.assertIn("conflict", result.lower())

    def test_conflicting_image_times_are_not_reported_as_latest(self):
        self.rows.append({"location_id": "Pine", "image_file": "c.jpg",
                          "class": "fox", "manual_label": "",
                          "timestamp_exif": "2026-01-05T10:00:00"})
        result = answer_query(self.rows, {"action": "latest", "species": "fox"})
        self.assertIn("2026-01-02", result)
        self.assertIn("conflict", result.lower())

    def test_missing_image_identity_is_not_counted(self):
        self.rows.append({"location_id": "Pine", "image_file": "",
                          "class": "fox", "manual_label": "",
                          "timestamp_exif": "2026-01-05T10:00:00"})
        result = answer_query(self.rows, {"action": "count", "species": "fox"})
        self.assertIn("2 images", result)
        self.assertIn("incomplete", result.lower())

    def test_unexpected_query_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            answer_query(self.rows, {"action": "count", "species": "fox", "delete": True})

    def test_species_with_unrecognized_restriction_is_not_broadened(self):
        with self.assertRaises(ValueError):
            answer_query(self.rows, {"action": "count", "species": "fox except albinos"})

    def test_latest_question(self):
        self.assertEqual(parse_question("When was the last fox sighting?"),
                         {"action": "latest", "species": "fox"})

    def test_oversized_question_is_rejected_server_side(self):
        with self.assertRaisesRegex(ValueError, "500"):
            parse_question("How many images of " + "x" * 501)

    def test_invalid_date_range_is_rejected(self):
        with self.assertRaises(ValueError):
            answer_query(self.rows, {"action": "count", "species": "fox",
                                     "start": "2026-02-01", "end": "2026-01-01"})

    def test_alias_and_date_filter_return_no_matching_images(self):
        result = answer_query(self.rows, {"action": "count", "species": "fuchs",
                                          "start": "2026-02-01", "end": "2026-02-28"})
        self.assertIn("fox", result)
        self.assertIn("0 images", result)

    def test_rejects_unrepresentable_restriction(self):
        with self.assertRaises(ValueError):
            parse_question("When was the last fox with an injured leg seen?")

    def test_count_question_with_location_and_dates(self):
        self.assertEqual(
            parse_question("How many images of fox at Oak from 2026-01-01 to 2026-01-31?"),
            {"action": "count", "species": "fox", "location": "Oak",
             "start": "2026-01-01", "end": "2026-01-31"},
        )

    def test_prepared_answer_keeps_facts_separate_from_model_output(self):
        requests = []

        def explain(messages):
            requests.append(messages)
            return "A possible explanation."

        facts, explanation = prepare_answer(
            self.rows, "When was the last fox sighting?", explain
        )
        self.assertIn("2026-01-04", facts)
        self.assertEqual(explanation, "A possible explanation.")
        self.assertIn(facts, requests[0][-1]["content"])

    def test_unsupported_question_does_not_invoke_model(self):
        def unexpected(_messages):
            self.fail("unsupported questions must not invoke the model")

        with self.assertRaises(ValueError):
            prepare_answer(self.rows, "Where are injured foxes?", unexpected)
