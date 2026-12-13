import unittest
from unittest.mock import patch

from src.labelling import species
from web.sightings_chat import answer_query, parse_question, prepare_answer


class SightingsQueryTests(unittest.TestCase):
    def test_examples_follow_configured_species_emojis(self):
        with patch.dict(
            species.LABEL_EMOJIS, {"fox": "🐈", "hare": "🐐", "badger": "🐻"}
        ):
            _, messages = prepare_answer(
                self.rows, "When was the last fox sighting?", lambda value: value
            )
        examples = " ".join(message["content"] for message in messages[:-1])
        self.assertIn("only 🐈 fox", examples)
        self.assertIn("only 🐐 hare", examples)
        self.assertIn("only 🐻 badger", examples)
        self.assertNotIn("🦊", examples)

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
        result = answer_query(self.rows, "latest", "fox")
        self.assertIn("4. Jan 26 10:00", result)
        self.assertIn("Pine", result)

    def test_count_is_unique_images_with_location_filter(self):
        result = answer_query(self.rows, "count", "fox at Oak")
        self.assertIn("1 image", result)
        self.assertIn("Oak", result)

    def test_unknown_species_does_not_broaden_query(self):
        with self.assertRaises(ValueError):
            answer_query(self.rows, "count", "elephant")

    def test_conflicting_image_labels_are_not_reported_as_verified(self):
        self.rows.append({"location_id": "Pine", "image_file": "c.jpg",
                          "class": "hare", "manual_label": "",
                          "timestamp_exif": "2026-01-04T10:00:00"})
        result = answer_query(self.rows, "count", "fox")
        self.assertIn("1 image", result)
        self.assertIn("conflict", result.lower())

    def test_conflicting_image_times_are_not_reported_as_latest(self):
        self.rows.append({"location_id": "Pine", "image_file": "c.jpg",
                          "class": "fox", "manual_label": "",
                          "timestamp_exif": "2026-01-05T10:00:00"})
        result = answer_query(self.rows, "latest", "fox")
        self.assertIn("2. Jan 26 10:00", result)
        self.assertIn("conflict", result.lower())

    def test_conflict_notice_only_appears_when_a_conflict_matches(self):
        self.rows.append({"location_id": "Pine", "image_file": "c.jpg",
                          "class": "hare", "timestamp_exif": "2026-01-04T10:00:00"})
        self.assertNotIn("conflict", answer_query(self.rows, "count", "fox at Oak").lower())
        self.assertIn("conflict", answer_query(self.rows, "count", "fox at Pine").lower())
        _, messages = prepare_answer(
            self.rows, "How many foxes at Oak?", lambda m: m
        )
        self.assertNotIn("conflicting image records", str(messages).lower())

    def test_summary_counts_unique_images_by_effective_label_for_selected_filters(self):
        rows = [
            {"location_id": "Oak", "image_file": "a.jpg", "class": "fox",
             "timestamp_exif": "2026-12-01T10:00:00"},
            {"location_id": "Oak", "image_file": "a.jpg", "class": "fox",
             "timestamp_exif": "2026-12-01T10:00:00"},
            {"location_id": "Oak", "image_file": "b.jpg", "class": "fox",
             "manual_label": "hare", "timestamp_exif": "2026-12-02T10:00:00"},
            {"location_id": "Oak", "image_file": "c.jpg", "class": "fox",
             "timestamp_exif": "2026-11-02T10:00:00"},
            {"location_id": "Pine", "image_file": "d.jpg", "class": "fox",
             "timestamp_exif": "2026-12-03T10:00:00"},
            {"location_id": "Oak", "image_file": "e.jpg", "class": "fox",
             "timestamp_exif": "2026-12-04T10:00:00"},
            {"location_id": "Oak", "image_file": "e.jpg", "class": "hare",
             "timestamp_exif": "2026-12-04T10:00:00"},
        ]
        facts, messages = prepare_answer(rows, "Summarise December at Oak.", lambda m: m)
        self.assertIn("December (all years)", facts)
        self.assertIn("2 images", facts)
        self.assertIn("1 🦊 fox", facts)
        self.assertIn("1 🐇 hare", facts)
        self.assertIn("2. Dec 26 10:00", facts)
        self.assertIn("conflict", facts.lower())
        self.assertEqual(messages[-1]["content"], facts)

    def test_summary_supports_date_year_and_empty_results(self):
        rows = [
            {"location_id": "Oak", "image_file": "a.jpg", "class": "fox",
             "timestamp_exif": "2025-12-01T10:00:00"},
            {"location_id": "Oak", "image_file": "b.jpg", "class": "hare",
             "timestamp_exif": "2026-12-01T10:00:00"},
        ]
        facts, _ = prepare_answer(rows, "Summarize December 2026 at Oak?", lambda m: m)
        self.assertIn("1 image", facts)
        self.assertIn("🐇 hare", facts)
        self.assertNotIn("🦊 fox", facts)
        facts, _ = prepare_answer(rows, "Summary of December 2024 at Oak.", lambda m: m)
        self.assertIn("0 images", facts)
        self.assertNotIn("Latest", facts)

    def test_summary_rejects_unrecognized_restrictions(self):
        for question in ("Summarise December at Oak with injuries.",
                         "Summarise December at Missing."):
            with self.subTest(question=question), self.assertRaises(ValueError):
                prepare_answer(self.rows, question, lambda m: m)

    def test_missing_image_identity_is_not_counted(self):
        self.rows.append({"location_id": "Pine", "image_file": "",
                          "class": "fox", "manual_label": "",
                          "timestamp_exif": "2026-01-05T10:00:00"})
        result = answer_query(self.rows, "count", "fox")
        self.assertIn("2 images", result)
        self.assertIn("incomplete", result.lower())

    def test_species_with_unrecognized_restriction_is_not_broadened(self):
        with self.assertRaises(ValueError):
            answer_query(self.rows, "count", "fox except albinos")

    def test_latest_question(self):
        self.assertEqual(parse_question("When was the last fox sighting?"), ("latest", "fox"))

    def test_latest_sighted_wording_preserves_gallery_filters(self):
        for question, expected in (
            ("When was the last fox sighted?", "4. Jan 26 10:00"),
            ("When was the last fox sighted at Oak?", "2. Jan 26 10:00"),
            ("When were foxes last sighted at Pine?", "4. Jan 26 10:00"),
        ):
            with self.subTest(question=question):
                facts, _ = prepare_answer(self.rows, question, lambda messages: messages)
                self.assertIn(expected, facts)

    def test_count_questions_with_were_there_preserve_gallery_filters(self):
        for question, expected in (
            ("How many images were there of foxes?", "2 images"),
            ("How many photos were there of foxes at Oak?", "1 image"),
            ("How many images were there of foxes from 2026-01-03 to 2026-01-05?", "1 image"),
            ("How many images of foxes were there?", "2 images"),
        ):
            with self.subTest(question=question):
                facts, _ = prepare_answer(self.rows, question, lambda messages: messages)
                self.assertIn(expected, facts)

    def test_new_question_wording_rejects_unrecognized_restrictions(self):
        def unexpected(_messages):
            self.fail("unsupported questions must not invoke the model")

        for question in (
            "When was the last fox sighted with an injured leg?",
            "How many images were there of foxes with an injured leg?",
            "How many images of foxes with an injured leg were there?",
        ):
            with self.subTest(question=question), self.assertRaises(ValueError):
                prepare_answer(self.rows, question, unexpected)

    def test_oversized_question_is_rejected_server_side(self):
        with self.assertRaisesRegex(ValueError, "500"):
            parse_question("How many images of " + "x" * 501)

    def test_invalid_date_range_is_rejected(self):
        with self.assertRaises(ValueError):
            answer_query(self.rows, "count", "fox from 2026-02-01 to 2026-01-01")

    def test_alias_and_date_filter_return_no_matching_images(self):
        result = answer_query(self.rows, "count", "fuchs from 2026-02-01 to 2026-02-28")
        self.assertIn("fox", result)
        self.assertIn("0 images", result)

    def test_rejects_unrepresentable_restriction(self):
        with self.assertRaises(ValueError):
            parse_question("When was the last fox with an injured leg seen?")

    def test_count_question_with_location_and_dates(self):
        facts, _ = prepare_answer(
            self.rows, "How many images of fox at Oak from 2026-01-01 to 2026-01-31?",
            lambda m: m,
        )
        self.assertIn("1 image", facts)
        self.assertIn("Oak", facts)

    def test_prepared_answer_keeps_facts_separate_from_model_output(self):
        requests = []

        def explain(messages):
            requests.append(messages)
            return "A possible explanation."

        facts, explanation = prepare_answer(
            self.rows, "When was the last fox sighting?", explain
        )
        self.assertIn("4. Jan 26 10:00", facts)
        self.assertEqual(explanation, "A possible explanation.")
        self.assertIn(facts, requests[0][-1]["content"])

    def test_summary_prompt_limits_response_to_supplied_facts(self):
        question = "When were foxes last seen?"
        facts, messages = prepare_answer(self.rows, question, lambda messages: messages)

        instructions = messages[0]["content"].lower()
        self.assertIn("output only the summary", instructions)
        self.assertIn("do not add information", instructions)
        self.assertIn("copy the date and time exactly", instructions)
        self.assertIn("images are photos, not animals", instructions)
        self.assertEqual(messages[-1], {"role": "user", "content": facts})
        self.assertNotIn(question, [message["content"] for message in messages])
        self.assertTrue(any(message["role"] == "assistant" for message in messages))

    def test_unsupported_question_does_not_invoke_model(self):
        def unexpected(_messages):
            self.fail("unsupported questions must not invoke the model")

        with self.assertRaises(ValueError):
            prepare_answer(self.rows, "Where are injured foxes?", unexpected)

    def test_chat_uses_gallery_plural_lighting_and_relative_date_filters(self):
        rows = [
            {"location_id": "Oak", "image_file": "night.jpg", "class": "fox",
             "manual_label": "", "timestamp_exif": "2026-01-02T10:00:00", "lighting": "dark"},
            {"location_id": "Oak", "image_file": "day.jpg", "class": "fox",
             "manual_label": "", "timestamp_exif": "2026-01-03T10:00:00", "lighting": "bright"},
        ]
        facts, _ = prepare_answer(rows, "How many foxes at night in 2026?", lambda m: m)
        self.assertIn("1 image", facts)
        self.assertIn("dark lighting", facts.lower())

    def test_chat_describes_lighting_without_inventing_time_of_day(self):
        _, messages = prepare_answer(
            self.rows, "How many foxes at night?", lambda m: m
        )
        self.assertIn("lighting, not time of day", messages[0]["content"])
        self.assertTrue(any("dark lighting" in message["content"] for message in messages))
        self.assertFalse(any(
            "at night" in message["content"] for message in messages
            if message["role"] == "assistant"
        ))

    def test_raccoon_december_example_counts_only_december(self):
        rows = [
            {"location_id": "Oak", "image_file": "a.jpg", "class": "raccoon",
             "timestamp_exif": "2025-12-01T10:00:00"},
            {"location_id": "Oak", "image_file": "b.jpg", "class": "raccoon",
             "timestamp_exif": "2026-12-01T10:00:00"},
            {"location_id": "Oak", "image_file": "c.jpg", "class": "raccoon",
             "timestamp_exif": "2026-11-01T10:00:00"},
        ]
        facts, _ = prepare_answer(rows, "How many raccoons in December?", lambda m: m)
        self.assertIn("2 images", facts)

    def test_chat_rejects_unrecognized_condition_even_with_gallery_filter(self):
        with self.assertRaises(ValueError):
            prepare_answer(self.rows, "How many foxes at night with an injured leg?", lambda m: m)

    def test_chat_rejects_invalid_date_instead_of_dropping_it(self):
        with self.assertRaises(ValueError):
            prepare_answer(self.rows, "How many foxes from 2026-02-30 to 2026-03-01?", lambda m: m)

    def test_chat_supports_gallery_location_prefix_and_exclusion(self):
        rows = [
            {"location_id": "Sauloch vorne", "image_file": "a.jpg", "class": "fox",
             "manual_label": "", "timestamp_exif": "2026-01-02T10:00:00"},
            {"location_id": "Sauloch hinten", "image_file": "b.jpg", "class": "fox",
             "manual_label": "", "timestamp_exif": "2026-01-03T10:00:00"},
            {"location_id": "Oak", "image_file": "c.jpg", "class": "fox",
             "manual_label": "", "timestamp_exif": "2026-01-04T10:00:00"},
        ]
        facts, _ = prepare_answer(rows, "How many foxes at Sauloch?", lambda m: m)
        self.assertIn("2 images", facts)
        facts, _ = prepare_answer(rows, "How many foxes except Oak?", lambda m: m)
        self.assertIn("2 images", facts)

    def test_conflicting_review_conditions_are_not_silently_discarded(self):
        with self.assertRaises(ValueError):
            prepare_answer(self.rows, "How many reviewed unreviewed foxes?", lambda m: m)

    def test_contradictory_species_are_not_silently_broadened(self):
        with self.assertRaises(ValueError):
            prepare_answer(self.rows, "How many foxes except foxes?", lambda m: m)

    def test_incomplete_filter_is_not_silently_dropped(self):
        for question in ("How many foxes and?", "How many foxes at?"):
            with self.subTest(question=question), self.assertRaises(ValueError):
                prepare_answer(self.rows, question, lambda m: m)

    def test_natural_latest_question(self):
        facts, _ = prepare_answer(self.rows, "When were foxes last seen at Pine?", lambda m: m)
        self.assertIn("4. Jan 26 10:00", facts)

    def test_latest_uses_berlin_summer_time_for_fixed_cet_camera_timestamp(self):
        rows = [{"location_id": "Oak", "image_file": "a.jpg", "class": "fox",
                 "manual_label": "", "timestamp_exif": "2026-07-01T23:30:00"}]
        self.assertIn("2. Jul 26 00:30", answer_query(rows, "latest", "fox"))

    def test_gallery_temperature_review_and_date_filters_combine(self):
        rows = [
            {"location_id": "Oak", "image_file": "a.jpg", "class": "fox",
             "manual_label": "fox", "timestamp_exif": "2026-01-02T10:00:00",
             "temperature_celsius": "-2"},
            {"location_id": "Oak", "image_file": "b.jpg", "class": "fox",
             "manual_label": "", "timestamp_exif": "2026-01-03T10:00:00",
             "temperature_celsius": "-2"},
            {"location_id": "Oak", "image_file": "c.jpg", "class": "fox",
             "manual_label": "fox", "timestamp_exif": "2026-01-04T10:00:00",
             "temperature_celsius": "4"},
        ]
        facts, _ = prepare_answer(
            rows, "How many reviewed foxes in 2026 below 0 C?", lambda m: m
        )
        self.assertIn("1 image", facts)

    def test_non_numeric_temperature_comparison_is_rejected(self):
        with self.assertRaises(ValueError):
            prepare_answer(self.rows, "How many foxes above 5?", lambda m: m)

    def test_or_between_different_filter_types_is_not_treated_as_and(self):
        with self.assertRaises(ValueError):
            prepare_answer(self.rows, "How many foxes or at night?", lambda m: m)

    def test_or_between_species_uses_gallery_alternatives(self):
        facts, _ = prepare_answer(self.rows, "How many foxes or hares?", lambda m: m)
        self.assertIn("3 images", facts)
