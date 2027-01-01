"""Tests for ballistics calculations, cartridge configuration, and web interface."""

import asyncio
import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
from nicegui import Client, core, run
from nicegui.testing import User
from web import app as web_app
from web import ballistics
from web.camera_map import Camera, WindHour


class TestBallisticsConfig(unittest.TestCase):
    def test_default_cartridges_include_rws_308_short_rifle(self):
        cartridges = ballistics.load_cartridges()
        self.assertGreaterEqual(len(cartridges), 8)

        rws_308 = cartridges[0]
        self.assertEqual(rws_308.id, "rws-308-win-hit-short-rifle")
        self.assertIn("RWS .308 Win. HIT Short Rifle", rws_308.name)
        self.assertEqual(rws_308.caliber, ".308 Win.")
        self.assertAlmostEqual(rws_308.bullet_weight_g, 9.7)
        self.assertAlmostEqual(rws_308.muzzle_velocity_mps, 870.0)
        self.assertAlmostEqual(rws_308.ballistic_coefficient, 0.386)
        self.assertAlmostEqual(rws_308.bullet_diameter_mm, 7.82)
        self.assertAlmostEqual(rws_308.sight_height_cm, 5.0)
        self.assertAlmostEqual(rws_308.zero_distance_m, 100.0)
        self.assertAlmostEqual(rws_308.zero_height_cm, 4.0)

    def test_default_cartridges_include_common_calibers(self):
        cartridges = ballistics.load_cartridges()
        names = {c.name for c in cartridges}
        self.assertTrue(any("Hornady .308 Win. ECX" in name for name in names))
        self.assertTrue(any("Sellier & Bellot .308 Win." in name for name in names))
        self.assertTrue(any("Hornady .223 Rem. NTX" in name for name in names))
        self.assertTrue(any("Hornady .223 Rem. ECX" in name for name in names))
        calibers = {c.caliber for c in cartridges}
        for expected in (
            ".308 Win.",
            ".30-06 Spring.",
            "8x57 IS",
            "7x64",
            "9.3x62",
            ".300 Win. Mag.",
            "6.5 Creedmoor",
            ".223 Rem.",
            ".17 Hornet",
            "9 mm Luger",
            ".357 Magnum",
            "6.5x55 SE",
            "9.3x74R",
            ".375 H&H Mag.",
            ".44 Rem. Mag.",
            ".30-30 Win.",
        ):
            self.assertIn(expected, calibers)

    def test_load_cartridges_uses_config_file_when_present(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "custom_cartridges.json"
            config_path.write_text(
                json.dumps(
                    {
                        "cartridges": [
                            {
                                "id": "custom-8x57",
                                "name": "Custom 8x57 IS Load",
                                "caliber": "8x57 IS",
                                "bullet_weight_g": 12.7,
                                "muzzle_velocity_mps": 770.0,
                                "ballistic_coefficient": 0.330,
                                "bullet_diameter_mm": 8.22,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            loaded = ballistics.load_cartridges(config_path=config_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].id, "custom-8x57")
            self.assertEqual(loaded[0].name, "Custom 8x57 IS Load")
            self.assertAlmostEqual(loaded[0].bullet_weight_g, 12.7)
            self.assertAlmostEqual(loaded[0].sight_height_cm, 5.0)
            self.assertAlmostEqual(loaded[0].zero_distance_m, 100.0)

    def test_load_cartridges_falls_back_to_defaults_on_corrupt_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "invalid.json"
            config_path.write_text("invalid json content", encoding="utf-8")
            loaded = ballistics.load_cartridges(config_path=config_path)
            self.assertEqual(len(loaded), len(ballistics.DEFAULT_CARTRIDGES))

    def test_filter_cartridges_by_fuzzy_query(self):
        options = {
            "rws-308": "RWS .308 Win. HIT Short Rifle (9.7g / 150gr)",
            "hornady-308": "Hornady .308 Win. ECX 8,1g/125grs",
            "sb-308": "Sellier & Bellot .308 Win. Vollmantel 8,0g/124grs",
            "hornady-223": "Hornady .223 Rem. NTX Bleifrei 2,3g/35grs",
        }

        # Multi-word query matching words out-of-order
        matched = ballistics.filter_cartridges_by_query(options, "RWS hit")
        self.assertEqual(list(matched.keys()), ["rws-308"])

        matched = ballistics.filter_cartridges_by_query(options, "hit 150")
        self.assertEqual(list(matched.keys()), ["rws-308"])

        # Number and unit query
        matched = ballistics.filter_cartridges_by_query(options, "vollmantel 8g")
        self.assertEqual(list(matched.keys()), ["sb-308"])

        # Typo tolerant fuzzy match
        matched = ballistics.filter_cartridges_by_query(options, "horndy 223")
        self.assertEqual(list(matched.keys()), ["hornady-223"])

        # Empty query preserves all options
        self.assertEqual(ballistics.filter_cartridges_by_query(options, ""), options)


class TestBallisticsWind(unittest.TestCase):
    def test_max_seat_wind_speed_calculates_max_over_n_hours(self):
        now = datetime(2026, 11, 3, 12, 0, tzinfo=UTC)
        wind_data = {
            "Seat1": [
                WindHour(pd.Timestamp("2026-11-03 12:00:00+00:00"), 10.0, 90.0, 15.0),
                WindHour(pd.Timestamp("2026-11-03 13:00:00+00:00"), 22.0, 90.0, 28.0),
                WindHour(pd.Timestamp("2026-11-03 14:00:00+00:00"), 15.0, 90.0, 20.0),
                WindHour(pd.Timestamp("2026-11-03 15:00:00+00:00"), 35.0, 90.0, 42.0),
            ],
            "Seat2": [
                WindHour(pd.Timestamp("2026-11-03 12:00:00+00:00"), 8.0, 90.0, 12.0),
                WindHour(pd.Timestamp("2026-11-03 13:00:00+00:00"), 18.0, 90.0, 25.0),
                WindHour(pd.Timestamp("2026-11-03 14:00:00+00:00"), 25.0, 90.0, 30.0),
                WindHour(pd.Timestamp("2026-11-03 15:00:00+00:00"), 20.0, 90.0, 25.0),
            ],
        }

        # 2 hours horizon: 12:00 and 13:00 -> max speed is 22.0
        self.assertAlmostEqual(
            ballistics.max_seat_wind_speed(wind_data, hours_ahead=2, now=now), 22.0
        )
        # 3 hours horizon: 12:00, 13:00, 14:00 -> max speed is 25.0 (from Seat2 at 14:00)
        self.assertAlmostEqual(
            ballistics.max_seat_wind_speed(wind_data, hours_ahead=3, now=now), 25.0
        )
        # 4 hours horizon: includes 15:00 -> max speed is 35.0 (from Seat1 at 15:00)
        self.assertAlmostEqual(
            ballistics.max_seat_wind_speed(wind_data, hours_ahead=4, now=now), 35.0
        )

    def test_max_seat_wind_speed_empty(self):
        self.assertEqual(ballistics.max_seat_wind_speed({}, 5), 0.0)
        self.assertEqual(ballistics.max_seat_wind_speed({"Seat": []}, 0), 0.0)

    def test_get_max_seat_wind_handles_missing_file(self):
        speed, seats = ballistics.get_max_seat_wind(
            hours_ahead=5, locations_path=Path("/nonexistent/cameras.json")
        )
        self.assertEqual(speed, 0.0)
        self.assertEqual(seats, 0)

    def test_get_max_seat_wind_calculates_worst_case_across_seats(self):
        cam1 = Camera("Seat_1", 48.0, 9.0, view_direction=0.0, view_angle=60.0)
        cam2 = Camera("Seat_2", 48.0, 9.0, view_direction=90.0, view_angle=60.0)
        now = datetime.now(UTC)
        wind_data = {
            "Seat_1": [WindHour(pd.Timestamp(now), 15.0, 0.0, 20.0)],
            "Seat_2": [WindHour(pd.Timestamp(now), 22.0, 0.0, 30.0)],
        }
        with (
            patch("web.ballistics.read_camera_locations", return_value=[cam1, cam2]),
            patch("web.ballistics.fetch_wind", return_value=wind_data),
        ):
            speed, seats = ballistics.get_max_seat_wind(hours_ahead=1, now=now)
            self.assertEqual(seats, 2)
            # Max speed over all seats assuming 90-degree crosswind
            self.assertAlmostEqual(speed, 22.0)


class TestBallisticsTrajectory(unittest.TestCase):
    def test_compute_trajectory_matches_reference_ballistics(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        result = ballistics.compute_trajectory(cartridge, wind_speed_kmh=0.0)

        # Muzzle energy E0 ~ 3671 J
        self.assertAlmostEqual(result.e0_j, 3671.0, delta=20.0)
        # Energy at 100m E100 ~ 3026 J
        self.assertAlmostEqual(result.e100_j, 3026.0, delta=20.0)
        # GEE distance ~ 180 m
        self.assertAlmostEqual(result.gee_distance_m, 180.0, delta=5.0)
        # Sighting at 100m is +4.0 cm
        idx_100 = int(np.abs(result.distances - 100.0).argmin())
        self.assertAlmostEqual(result.heights_cm[idx_100], 4.0, delta=0.2)
        # Max trajectory height
        self.assertAlmostEqual(result.max_height_cm, 4.08, delta=0.2)
        self.assertAlmostEqual(result.max_height_distance_m, 110.0, delta=10.0)
        # Without wind, windage is 0 everywhere
        self.assertAlmostEqual(result.wind_drift_100m_cm, 0.0, places=3)
        self.assertAlmostEqual(result.wind_drift_200m_cm, 0.0, places=3)

    def test_compute_trajectory_with_side_wind(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        result = ballistics.compute_trajectory(cartridge, wind_speed_kmh=20.0)

        # Side wind causes positive deflection
        self.assertGreater(result.wind_drift_100m_cm, 2.0)
        self.assertGreater(result.wind_drift_200m_cm, result.wind_drift_100m_cm)
        self.assertGreater(result.wind_drift_300m_cm, result.wind_drift_200m_cm)

    def test_generate_ballistics_plot_svg(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        result = ballistics.compute_trajectory(cartridge, wind_speed_kmh=15.0)
        svg = ballistics.generate_ballistics_plot_svg(
            cartridge, result, wind_speed_kmh=15.0
        )

        self.assertIn("<svg", svg)
        self.assertIn('width="100%"', svg)
        self.assertIn('height="auto"', svg)
        self.assertIn("Ballistic Curves: RWS .308 Win. HIT Short Rifle", svg)
        self.assertIn("Trajectory (cm)", svg)
        self.assertIn("Wind Drift (cm)", svg)
        self.assertIn("Velocity (m/s)", svg)
        self.assertIn("Energy (J)", svg)
        self.assertIn("2000 J", svg)
        self.assertIn("+4 cm limit", svg)

    def test_plot_labels_use_requested_language(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        result = ballistics.compute_trajectory(cartridge, wind_speed_kmh=15.0)
        svg = ballistics.generate_ballistics_plot_svg(
            cartridge, result, wind_speed_kmh=15.0, language="de"
        )
        self.assertIn("Flugbahn (cm)", svg)
        self.assertIn("Winddrift (cm)", svg)
        self.assertIn("Entfernung (m)", svg)
        self.assertNotIn("Trajectory (cm)", svg)

    def test_angle_trajectories_start_at_launch_height_and_end_on_ground(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        trajectories = ballistics.compute_angle_trajectories(cartridge)

        self.assertEqual([t.angle_deg for t in trajectories], list(range(0, 81, 10)))
        for t in trajectories:
            self.assertAlmostEqual(t.distances_m[0], 0.0, places=6)
            self.assertAlmostEqual(t.heights_m[0], 1.0, places=6)
            self.assertAlmostEqual(t.heights_m[-1], 0.0, places=6)
            self.assertTrue(np.all(t.heights_m >= 0.0))
            self.assertAlmostEqual(t.impact_distance_m, t.distances_m[-1])
        muzzle_energy = ballistics.compute_trajectory(cartridge).e0_j
        for t in trajectories:
            self.assertEqual(len(t.energies_j), len(t.distances_m))
            self.assertAlmostEqual(t.energies_j[0], muzzle_energy, delta=1.0)
            self.assertAlmostEqual(t.energies_j[-1], t.impact_energy_j)
            # Drag slows the bullet far below muzzle energy, but it still lands with some
            self.assertGreater(t.impact_energy_j, 1.0)
            if t.angle_deg >= 10:
                self.assertLess(t.impact_energy_j, 0.5 * muzzle_energy)
        muzzle_velocity = ballistics.compute_trajectory(cartridge).v0_mps
        for t in trajectories:
            self.assertEqual(len(t.velocities_mps), len(t.distances_m))
            self.assertAlmostEqual(t.velocities_mps[0], muzzle_velocity, delta=1.0)
            self.assertAlmostEqual(t.velocities_mps[-1], t.impact_velocity_mps)
            self.assertLess(t.impact_velocity_mps, muzzle_velocity)
        # A horizontal shot from 1 m lands within a few hundred metres
        self.assertGreater(trajectories[0].impact_distance_m, 100.0)
        self.assertLess(trajectories[0].impact_distance_m, 1000.0)

        apexes = [t.apex_height_m for t in trajectories]
        self.assertEqual(apexes, sorted(apexes))
        # With drag the maximum range occurs below 45 degrees
        ranges = [t.impact_distance_m for t in trajectories]
        best = trajectories[int(np.argmax(ranges))].angle_deg
        self.assertGreaterEqual(best, 20.0)
        self.assertLess(best, 45.0)
        self.assertGreater(ranges[3], 1000.0)

    def test_angle_trajectories_include_crosswind(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        calm = ballistics.compute_angle_trajectories(cartridge, wind_speed_kmh=0.0)
        windy = ballistics.compute_angle_trajectories(cartridge, wind_speed_kmh=15.0)
        self.assertIsNone(ballistics.crosswind(0.0))
        self.assertEqual(len(ballistics.crosswind(15.0)), 1)
        # A sideways wind changes the vertical-plane drag, so the energy profile differs
        self.assertFalse(
            np.allclose(calm[2].energies_j, windy[2].energies_j, rtol=0.0, atol=1e-3)
        )

    def test_angle_trajectory_panel_labels_are_localised(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        svg = ballistics.generate_angle_plot_svg(cartridge)
        self.assertIn("Trajectories by launch angle", svg)
        self.assertIn("Height (m)", svg)
        self.assertIn("Launch point (1 m)", svg)
        for angle in range(0, 81, 10):
            self.assertIn(f"{angle}° (impact at", svg)
        self.assertIn("Velocity along trajectories by launch angle", svg)
        self.assertIn("Energy along trajectories by launch angle", svg)
        self.assertIn("Air rifle limit (7.5 J, generally not harmful below)", svg)
        self.assertIn("Energy (J, logarithmic)", svg)
        farthest = max(
            ballistics.compute_angle_trajectories(cartridge),
            key=lambda t: t.impact_distance_m,
        )
        self.assertIn(
            f"Max. impact distance: {farthest.impact_distance_m:.0f} m "
            f"(at {farthest.angle_deg:.0f}°)",
            svg,
        )
        self.assertIn(f"Impact energy: {farthest.impact_energy_j:.0f} J", svg)
        self.assertIn(f"m, {farthest.impact_energy_j:.0f} J)", svg)

        german = ballistics.generate_angle_plot_svg(cartridge, language="de")
        self.assertIn("Flugbahnen nach Abschusswinkel", german)
        self.assertIn("Max. Aufschlagentfernung:", german)
        self.assertIn("Aufschlagenergie:", german)
        self.assertIn("Energie entlang der Flugbahnen", german)
        self.assertIn("Geschwindigkeit entlang der Flugbahnen", german)
        self.assertIn("Höhe (m)", german)
        self.assertNotIn("Height (m)", german)

    def test_seat_shots_scan_in_one_degree_steps_to_safe_limit(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        shots = ballistics.compute_seat_shots(cartridge, 4.0)

        angles = [s.angle_deg for s in shots]
        self.assertEqual(angles, [float(a) for a in range(0, -11, -1)])
        for s in shots:
            self.assertAlmostEqual(s.distances_m[0], 0.0, places=6)
            self.assertAlmostEqual(s.heights_m[0], 4.0, places=6)
            self.assertAlmostEqual(s.heights_m[-1], 0.0, places=6)
            self.assertAlmostEqual(s.impact_distance_m, s.distances_m[-1])
        # Impact angle grows as the shot is angled down; the scan stops at the threshold
        impact_angles = [s.impact_angle_deg for s in shots]
        self.assertEqual(impact_angles, sorted(impact_angles))
        self.assertLess(impact_angles[-2], ballistics.RICOCHET_ANGLE_DEG)
        self.assertGreaterEqual(impact_angles[-1], ballistics.RICOCHET_ANGLE_DEG)
        # Horizontal shot lands far away and flat; the limit shot lands close by
        self.assertGreater(shots[0].impact_distance_m, 300.0)
        self.assertLess(shots[0].impact_angle_deg, 3.0)
        self.assertAlmostEqual(shots[-1].impact_distance_m, 22.7, delta=0.5)

    def test_max_safe_distance_moves_with_seat_height(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        low = ballistics.compute_seat_shots(cartridge, 4.0)
        high = ballistics.compute_seat_shots(cartridge, 8.0)
        self.assertGreater(
            high[ballistics.max_safe_shot_index(high)].impact_distance_m,
            low[ballistics.max_safe_shot_index(low)].impact_distance_m,
        )

    def test_max_safe_shot_index_finds_first_shot_at_threshold(self):
        def shot(angle, impact):
            return ballistics.SeatShot(angle, np.zeros(2), np.zeros(2), 1.0, impact)

        shots = (shot(0, 0.9), shot(-1, 5.0), shot(-2, 10.02), shot(-3, 15.0))
        self.assertEqual(ballistics.max_safe_shot_index(shots), 2)
        self.assertIsNone(ballistics.max_safe_shot_index((shot(0, 0.9), shot(-1, 5.0))))

    def test_seat_shot_plot_highlights_max_safe_distance_and_ground_angles(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        shots = ballistics.compute_seat_shots(cartridge, 4.0)
        svg = ballistics.generate_seat_shot_plot_svg(cartridge, 4.0)
        self.assertIn("Shots from a 4 m seat", svg)
        self.assertIn("Seat (4 m)", svg)
        self.assertIn("Max. safe distance: 22.7 m (impact 10.0°)", svg)
        self.assertEqual(svg.count("max. safe distance"), 1)
        self.assertIn("-10° → hits ground at 10.0° after 22.7 m", svg)
        for s in shots:
            self.assertIn(f">{s.impact_angle_deg:.1f}°<", svg)

        german = ballistics.generate_seat_shot_plot_svg(cartridge, 8.0, language="de")
        self.assertIn("Schüsse vom 8 m hohen Ansitz", german)
        self.assertIn("Max. sichere Entfernung:", german)

    def test_ricochet_chains_bounce_at_each_angle_without_energy_loss(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        first_speed, chains = ballistics.compute_ricochet_trajectories(cartridge)
        self.assertEqual([c.bounce_angle_deg for c in chains], list(range(1, 21)))
        for chain in chains:
            # The horizontal shot starts 1 m up and first touches the ground at about 348 m
            self.assertAlmostEqual(chain.heights_m[0], 1.0, places=6)
            self.assertAlmostEqual(chain.impact_distances_m[0], 348.0, delta=2.0)
            self.assertTrue(np.all(chain.heights_m >= -1e-9))
            # Steep chains run until an impact is at or below the harm limit; shallow
            # chains can stop earlier because the bullet no longer rises off the ground
            self.assertLess(len(chain.impact_distances_m) - 1, ballistics.RICOCHET_MAX_BOUNCES)
            if chain.bounce_angle_deg >= 10.0:
                self.assertLess(chain.impact_energies_j[-1], ballistics.AIR_RIFLE_HARM_LIMIT_J)
                self.assertGreaterEqual(
                    chain.impact_energies_j[-2], ballistics.AIR_RIFLE_HARM_LIMIT_J
                )
            # Each ricochet keeps the previous impact energy; only drag removes energy
            self.assertGreater(len(chain.impact_distances_m), 2)
            self.assertTrue(np.all(np.diff(chain.impact_energies_j) <= 1e-6))
            self.assertTrue(np.all(np.diff(chain.impact_distances_m) > 0))
        # Shallow ricochets lose speed to drag over more impacts than steep ones
        self.assertGreater(len(chains[0].impact_distances_m), len(chains[-1].impact_distances_m))

    def test_ricochet_plot_labels_are_localised(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        svg = ballistics.generate_ricochet_plot_svg(cartridge)
        self.assertIn("Horizontal shot from 1 m, ricocheting at each ground impact", svg)
        self.assertIn("1° ricochet:", svg)
        self.assertIn("20° ricochet:", svg)
        german = ballistics.generate_ricochet_plot_svg(cartridge, language="de")
        self.assertIn("Horizontaler Schuss aus 1 m", german)

    def test_max_effective_crosswind_for_camera(self):
        # Camera facing North (0 deg) with 60 deg FOV (-30 deg to +30 deg)
        cam = Camera("Seat_North", 48.0, 9.0, view_direction=0.0, view_angle=60.0)
        # Wind blowing from East (90 deg) -> perpendicular to North (0 deg) is 90 deg -> relative crosswind is 100%
        wind = [WindHour(pd.Timestamp("2026-11-03 12:00:00+00:00"), 20.0, 90.0, 30.0)]
        cw = ballistics.max_effective_crosswind_for_camera(cam, wind)
        self.assertAlmostEqual(cw, 20.0)

        # Wind blowing from North (0 deg) -> headwind -> min crosswind at 0 deg, max at sector boundary +/-30 deg: sin(30) = 0.5 -> 10 km/h
        wind_head = [
            WindHour(pd.Timestamp("2026-11-03 12:00:00+00:00"), 20.0, 0.0, 30.0)
        ]
        cw_head = ballistics.max_effective_crosswind_for_camera(cam, wind_head)
        self.assertAlmostEqual(cw_head, 10.0)

    def test_compute_seat_drift_table(self):
        cartridge = ballistics.DEFAULT_CARTRIDGES[0]
        cam1 = Camera("Seat_1", 48.0, 9.0, view_direction=0.0, view_angle=60.0)
        cam2 = Camera("Seat_NoView", 48.0, 9.0)  # no view direction
        wind_data = {
            "Seat_1": [
                WindHour(pd.Timestamp("2026-11-03 12:00:00+00:00"), 20.0, 90.0, 30.0)
            ],
            "Seat_NoView": [
                WindHour(pd.Timestamp("2026-11-03 12:00:00+00:00"), 20.0, 90.0, 30.0)
            ],
        }

        with (
            patch("web.ballistics.read_camera_locations", return_value=[cam1, cam2]),
            patch("web.ballistics.fetch_wind", return_value=wind_data),
        ):
            table = ballistics.compute_seat_drift_table(cartridge, hours_ahead=1)
            self.assertEqual(len(table), 1)
            row = table[0]
            self.assertEqual(row["seat"], "Seat_1")
            self.assertEqual(row["max_crosswind"], "20.0 km/h")
            self.assertIn("cm", row["drift_50m"])
            self.assertIn("cm", row["drift_100m"])
            german = ballistics.compute_seat_drift_table(
                cartridge, hours_ahead=1, language="de"
            )
            self.assertIn("Sichtfeld", german[0]["view"])


class TestBallisticsWebPage(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        run.reset()
        Client.instances.clear()
        Client.auto_index_client = None
        core.script_mode = False
        core.script_client = None

    async def test_ballistics_page_elements(self):
        cameras = [
            Camera("Seat1", 48.65, 9.00, view_direction=90.0, view_angle=60.0),
            Camera("Seat2", 48.66, 9.01, view_direction=180.0, view_angle=45.0),
        ]
        now = datetime.now(UTC)
        fake_wind = {
            "Seat1": [
                WindHour(pd.Timestamp(now + timedelta(hours=i)), 12.0 + i, 90.0, 18.0)
                for i in range(10)
            ],
            "Seat2": [
                WindHour(pd.Timestamp(now + timedelta(hours=i)), 10.0 + i, 90.0, 15.0)
                for i in range(10)
            ],
        }

        with (
            patch("web.ballistics.read_camera_locations", return_value=cameras),
            patch("web.ballistics.fetch_wind", return_value=fake_wind),
        ):
            async with web_app.app.router.lifespan_context(web_app.app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=web_app.app),
                    base_url="http://test",
                ) as client:
                    user = User(client)
                    await user.open("/ballistics")
                    await user.should_see("Ballistics & Wind Drift")
                    await user.should_see("Hunting Caliber / Cartridge")
                    await user.should_see("Wind Horizon (hours)")
                    await user.should_see("Muzzle Energy (E0)")
                    await user.should_see("GEE / MRD")
                    await user.should_see("Max Trajectory Height")
                    await user.should_see("Ballistic Drop Table")
                    await user.should_see("Seat Maximum Wind Drift")

                    # Verify SVG and tables exist
                    svgs = user.find(marker="ballistics-svg").elements
                    self.assertEqual(len(svgs), 1)
                    self.assertEqual(len(user.find(marker="ballistics-angle-svg").elements), 1)
                    self.assertEqual(len(user.find(marker="ballistics-ricochet-svg").elements), 1)
                    await user.should_see("Ricochet after a horizontal shot from 1 m")

                    tables = user.find(marker="ballistics-table").elements
                    self.assertEqual(len(tables), 1)

                    seat_tables = user.find(marker="ballistics-seat-table").elements
                    self.assertEqual(len(seat_tables), 1)

                    await user.should_see("Seat height (m)")
                    seat_svg = next(iter(user.find(marker="ballistics-seat-svg").elements))
                    self.assertIn("Shots from a 4 m seat", seat_svg.content)
                    seat_input = next(
                        iter(user.find(marker="ballistics-seat-height-input").elements)
                    )
                    seat_input.set_value(8)
                    for _ in range(100):
                        seat_svgs = user.find(marker="ballistics-seat-svg").elements
                        if seat_svgs and "Shots from a 8 m seat" in next(iter(seat_svgs)).content:
                            break
                        await asyncio.sleep(0.1)
                    seat_svg = next(iter(user.find(marker="ballistics-seat-svg").elements))
                    self.assertIn("Shots from a 8 m seat", seat_svg.content)

    async def test_ballistics_page_and_plot_use_browser_language(self):
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch("web.ballistics.get_max_seat_wind", return_value=(0.0, 0)),
            patch("web.ballistics.compute_seat_drift_table", return_value=[]),
        ):
            for visitor in (False, True):
                with self.subTest(visitor=visitor), patch.object(web_app, "VISITOR_MODE", visitor):
                    async with web_app.app.router.lifespan_context(web_app.app):
                        async with (
                            httpx.AsyncClient(
                                transport=httpx.ASGITransport(app=web_app.app),
                                base_url="http://test",
                            ) as english,
                            httpx.AsyncClient(
                                transport=httpx.ASGITransport(app=web_app.app),
                                base_url="http://test",
                            ) as german,
                            httpx.AsyncClient(
                                transport=httpx.ASGITransport(app=web_app.app),
                                base_url="http://test",
                            ) as swabian,
                        ):
                            await german.post("/language/de")
                            await swabian.post("/language/swabian")
                            users = [User(client) for client in (english, german, swabian)]
                            for user in users:
                                await user.open("/ballistics")
                            for user, heading, column, axis in (
                                (users[0], "Ballistics & Wind Drift", "Distance", "Trajectory (cm)"),
                                (users[1], "Ballistik & Windabweichung", "Entfernung", "Flugbahn (cm)"),
                                (users[2], "Ballistik ond Windabweichung", "Entfernung", "Flugbahn (cm)"),
                            ):
                                await user.should_see(heading)
                                table = next(iter(user.find(marker="ballistics-table").elements))
                                self.assertIn(column, [item["label"] for item in table.columns])
                                svg = next(iter(user.find(marker="ballistics-svg").elements))
                                self.assertIn(axis, svg.content)
                run.reset()
