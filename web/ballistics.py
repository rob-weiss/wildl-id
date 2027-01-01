"""Ballistics computation and plotting for common hunting calibers with local seat wind."""

from __future__ import annotations

import difflib
import functools
import io
import json
import logging
import math
import os
import re
import dataclasses
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import py_ballisticcalc as pbc
from nicegui import run, ui
from py_ballisticcalc.unit import Angular, Distance, Energy, Velocity, Weight
from src import i18n
from web.camera_map import configured_locations_path, fetch_wind, read_camera_locations

logger = logging.getLogger(__name__)

DEFAULT_BALLISTICS_CONFIG = (
    Path(__file__).resolve().parents[1] / "config" / "ballistics.json"
)


@dataclass(frozen=True)
class Cartridge:
    id: str
    name: str
    caliber: str
    bullet_weight_g: float
    muzzle_velocity_mps: float
    ballistic_coefficient: float
    bullet_diameter_mm: float
    drag_table: str = "G1"
    sight_height_cm: float = 5.0
    zero_distance_m: float = 100.0
    zero_height_cm: float = 4.0
    description: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> Cartridge:
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            caliber=str(data.get("caliber", "")),
            bullet_weight_g=float(data["bullet_weight_g"]),
            muzzle_velocity_mps=float(data["muzzle_velocity_mps"]),
            ballistic_coefficient=float(data["ballistic_coefficient"]),
            bullet_diameter_mm=float(data.get("bullet_diameter_mm", 7.82)),
            drag_table=str(data.get("drag_table", "G1")),
            sight_height_cm=float(data.get("sight_height_cm", 5.0)),
            zero_distance_m=float(data.get("zero_distance_m", 100.0)),
            zero_height_cm=float(data.get("zero_height_cm", 4.0)),
            description=str(data.get("description", "")),
        )


DEFAULT_CARTRIDGES: tuple[Cartridge, ...] = (
    Cartridge(
        id="rws-308-win-hit-short-rifle",
        name="RWS .308 Win. HIT Short Rifle (9.7g / 150gr)",
        caliber=".308 Win",
        bullet_weight_g=9.7,
        muzzle_velocity_mps=870.0,
        ballistic_coefficient=0.386,
        bullet_diameter_mm=7.82,
        sight_height_cm=5.0,
        zero_distance_m=100.0,
        zero_height_cm=4.0,
        description="Lead-free copper bullet optimized for short barrels.",
    ),
    Cartridge(
        id="rws-30-06-spring-hit",
        name="RWS .30-06 Spring. HIT (10.7g / 165gr)",
        caliber=".30-06 Spring.",
        bullet_weight_g=10.7,
        muzzle_velocity_mps=840.0,
        ballistic_coefficient=0.400,
        bullet_diameter_mm=7.82,
        sight_height_cm=5.0,
        zero_distance_m=100.0,
        zero_height_cm=4.0,
        description="Versatile all-around hunting cartridge for medium and large game.",
    ),
    Cartridge(
        id="rws-8x57-is-hit",
        name="RWS 8x57 IS HIT (10.4g / 160gr)",
        caliber="8x57 IS",
        bullet_weight_g=10.4,
        muzzle_velocity_mps=820.0,
        ballistic_coefficient=0.334,
        bullet_diameter_mm=8.22,
        sight_height_cm=5.0,
        zero_distance_m=100.0,
        zero_height_cm=4.0,
        description="Traditional German driven-hunt and woodland caliber.",
    ),
    Cartridge(
        id="brenneke-7x64-tag",
        name="Brenneke 7x64 TAG (10.5g / 162gr)",
        caliber="7x64",
        bullet_weight_g=10.5,
        muzzle_velocity_mps=860.0,
        ballistic_coefficient=0.410,
        bullet_diameter_mm=7.25,
        sight_height_cm=5.0,
        zero_distance_m=100.0,
        zero_height_cm=4.0,
        description="Classic flat-shooting German universal cartridge.",
    ),
    Cartridge(
        id="rws-9-3x62-hit",
        name="RWS 9.3x62 HIT (16.2g / 250gr)",
        caliber="9.3x62",
        bullet_weight_g=16.2,
        muzzle_velocity_mps=740.0,
        ballistic_coefficient=0.360,
        bullet_diameter_mm=9.30,
        sight_height_cm=5.0,
        zero_distance_m=100.0,
        zero_height_cm=4.0,
        description="Heavy stopping caliber for wild boar and driven hunts.",
    ),
    Cartridge(
        id="rws-300-win-mag-hit",
        name="RWS .300 Win. Mag. HIT (10.7g / 165gr)",
        caliber=".300 Win. Mag.",
        bullet_weight_g=10.7,
        muzzle_velocity_mps=925.0,
        ballistic_coefficient=0.400,
        bullet_diameter_mm=7.82,
        sight_height_cm=5.0,
        zero_distance_m=100.0,
        zero_height_cm=4.0,
        description="High-velocity magnum caliber for extended hunting distances.",
    ),
    Cartridge(
        id="rws-6-5-creedmoor-hit",
        name="RWS 6.5 Creedmoor HIT (7.8g / 120gr)",
        caliber="6.5 Creedmoor",
        bullet_weight_g=7.8,
        muzzle_velocity_mps=870.0,
        ballistic_coefficient=0.380,
        bullet_diameter_mm=6.71,
        sight_height_cm=5.0,
        zero_distance_m=100.0,
        zero_height_cm=4.0,
        description="Modern low-recoil caliber with high precision.",
    ),
    Cartridge(
        id="rws-223-rem-target-elite",
        name="RWS .223 Rem. Target Elite Plus (3.4g / 52gr)",
        caliber=".223 Rem.",
        bullet_weight_g=3.4,
        muzzle_velocity_mps=1010.0,
        ballistic_coefficient=0.230,
        bullet_diameter_mm=5.69,
        sight_height_cm=5.0,
        zero_distance_m=100.0,
        zero_height_cm=4.0,
        description="Small-caliber predator and roe deer cartridge.",
    ),
)


@dataclass(frozen=True)
class BallisticResult:
    distances: np.ndarray
    heights_cm: np.ndarray
    velocities_mps: np.ndarray
    energies_j: np.ndarray
    windages_cm: np.ndarray
    gee_distance_m: float
    max_height_cm: float
    max_height_distance_m: float
    e0_j: float
    e100_j: float
    v0_mps: float
    v100_mps: float
    wind_drift_100m_cm: float
    wind_drift_200m_cm: float
    wind_drift_300m_cm: float


@dataclass(frozen=True)
class AngleTrajectory:
    angle_deg: float
    distances_m: np.ndarray
    heights_m: np.ndarray
    energies_j: np.ndarray
    velocities_mps: np.ndarray
    impact_distance_m: float
    impact_angle_deg: float
    apex_height_m: float
    impact_energy_j: float
    impact_velocity_mps: float


ANGLE_TRAJECTORY_DEGREES = tuple(range(0, 81, 10))
ANGLE_TRAJECTORY_LAUNCH_HEIGHT_M = 1.0


@dataclass(frozen=True)
class SeatShot:
    angle_deg: float
    distances_m: np.ndarray
    heights_m: np.ndarray
    impact_distance_m: float
    impact_angle_deg: float


SEAT_SHOT_STEP_DEG = 1.0
DEFAULT_SEAT_HEIGHT_M = 4.0
MIN_SEAT_HEIGHT_M = 1.0
MAX_SEAT_HEIGHT_M = 30.0
RICOCHET_ANGLE_DEG = 10.0
# Air rifle energy below which a shot is generally considered not harmful
AIR_RIFLE_HARM_LIMIT_J = 7.5


def configured_ballistics_path() -> Path:
    return Path(
        os.environ.get("WILDL_ID_BALLISTICS_CONFIG", str(DEFAULT_BALLISTICS_CONFIG))
    )


def load_cartridges(config_path: Path | None = None) -> list[Cartridge]:
    """Load cartridges from config file if available, otherwise return defaults."""
    path = config_path or configured_ballistics_path()
    if path.is_file():
        try:
            content = path.read_text(encoding="utf-8").strip()
            if content:
                data = json.loads(content)
                entries = data.get("cartridges", []) if isinstance(data, dict) else data
                parsed = [
                    Cartridge.from_dict(item)
                    for item in entries
                    if isinstance(item, dict)
                ]
                if parsed:
                    return parsed
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            logger.warning("Failed to load ballistics config from %s: %s", path, error)
    return list(DEFAULT_CARTRIDGES)


def normalize_search_text(text: str) -> str:
    """Normalize text by separating units/numbers and stripping non-alphanumeric chars."""
    separated = re.sub(r"([0-9]+)[,.]?([0-9]*)\s*([a-zA-Z]+)", r"\1 \2 \3", text)
    return re.sub(r"[^a-z0-9]+", " ", separated.lower()).strip()


def matches_fuzzy(label: str, query: str) -> bool:
    """Return True if all query tokens match or closely match words in label."""
    norm_query = normalize_search_text(query)
    tokens = norm_query.split()
    if not tokens:
        return True
    norm_label = normalize_search_text(label)
    label_words = norm_label.split()

    for token in tokens:
        if token in norm_label:
            continue
        if difflib.get_close_matches(token, label_words, n=1, cutoff=0.7):
            continue
        return False
    return True


def filter_cartridges_by_query(options: dict[str, str], query: str) -> dict[str, str]:
    """Filter cartridge options dictionary by fuzzy query."""
    if not query or not query.strip():
        return options
    matched = {
        cid: label for cid, label in options.items() if matches_fuzzy(label, query)
    }
    return matched if matched else options


def max_seat_wind_speed(
    wind_data: dict[str, list],
    hours_ahead: int,
    now: datetime | None = None,
) -> float:
    """Compute maximum wind speed in km/h across seats for the next n hours."""
    if not wind_data or hours_ahead <= 0:
        return 0.0
    now_ts = pd.Timestamp(now or datetime.now(UTC)).tz_convert("UTC")
    speeds: list[float] = []
    for seat_hours in wind_data.values():
        upcoming = [h for h in seat_hours if h.time >= now_ts][:hours_ahead]
        if not upcoming and seat_hours:
            upcoming = seat_hours[:hours_ahead]
        for hour in upcoming:
            speeds.append(float(hour.speed))
    return max(speeds) if speeds else 0.0


def get_max_seat_wind(
    hours_ahead: int,
    locations_path: Path | None = None,
    now: datetime | None = None,
) -> tuple[float, int]:
    """Fetch wind and return (max_wind_kmh, located_seat_count).

    Calculates worst-case side wind velocity across all seats over next n hours,
    assuming a 90-degree crosswind angle.
    """
    try:
        path = locations_path or configured_locations_path()
        if not path.is_file():
            return 0.0, 0
        cameras = read_camera_locations(path)
        located = [c for c in cameras if c.located]
        if not located:
            return 0.0, 0
        wind_data = fetch_wind(located)
        speed = max_seat_wind_speed(wind_data, hours_ahead, now=now)
        return speed, len(located)
    except Exception as error:
        logger.warning("Could not obtain seat wind: %s", error)
        return 0.0, 0


def max_effective_crosswind_for_camera(
    camera: Camera,
    wind_hours: list,
) -> float:
    """Calculate maximum effective crosswind speed in km/h across field of view."""
    if (
        not camera.has_view
        or camera.view_direction is None
        or camera.view_angle is None
    ):
        return max((float(h.speed) for h in wind_hours), default=0.0)

    half_angle = camera.view_angle / 2.0
    view_dir = camera.view_direction
    max_cw = 0.0

    for h in wind_hours:
        speed = float(h.speed)
        w_dir = float(h.direction)
        # Check if 90-degree relative crosswind angle falls inside the field of view
        hit_90 = False
        for target in (w_dir - 90.0, w_dir + 90.0):
            diff = (target - view_dir + 180.0) % 360.0 - 180.0
            if abs(diff) <= half_angle:
                max_cw = max(max_cw, speed)
                hit_90 = True
                break
        if not hit_90:
            phi_l = view_dir - half_angle
            phi_r = view_dir + half_angle
            sin_l = abs(math.sin(math.radians(w_dir - phi_l)))
            sin_r = abs(math.sin(math.radians(w_dir - phi_r)))
            effective = speed * max(sin_l, sin_r)
            max_cw = max(max_cw, effective)

    return max_cw


def compute_seat_drift_table(
    cartridge: Cartridge,
    hours_ahead: int,
    locations_path: Path | None = None,
    now: datetime | None = None,
    language: str = i18n.DEFAULT_LANGUAGE,
) -> list[dict[str, str]]:
    """Compute maximum wind drift for each seat at 50m and 100m for next n hours."""
    fov = i18n.default_catalogue().translate(language, "ballistics.fov")
    try:
        path = locations_path or configured_locations_path()
        if not path.is_file():
            return []
        cameras = read_camera_locations(path)
        view_cameras = [c for c in cameras if c.located and c.has_view]
        if not view_cameras:
            return []
        wind_data = fetch_wind(view_cameras)
        now_ts = pd.Timestamp(now or datetime.now(UTC)).tz_convert("UTC")

        rows = []
        for cam in view_cameras:
            seat_hours = wind_data.get(cam.location_id, [])
            upcoming = [h for h in seat_hours if h.time >= now_ts][:hours_ahead]
            if not upcoming and seat_hours:
                upcoming = seat_hours[:hours_ahead]

            max_cw = max_effective_crosswind_for_camera(cam, upcoming)
            if max_cw > 0:
                traj = compute_trajectory(
                    cartridge,
                    wind_speed_kmh=max_cw,
                    max_distance_m=100.0,
                    step_m=1.0,
                )
                idx_50 = int(np.abs(traj.distances - 50.0).argmin())
                idx_100 = int(np.abs(traj.distances - 100.0).argmin())
                drift_50 = abs(traj.windages_cm[idx_50])
                drift_100 = abs(traj.windages_cm[idx_100])
            else:
                drift_50 = 0.0
                drift_100 = 0.0

            rows.append(
                {
                    "seat": cam.location_id,
                    "view": f"{cam.view_direction:.0f}° ({fov} {cam.view_angle:.0f}°)",
                    "max_crosswind": f"{max_cw:.1f} km/h",
                    "drift_50m": f"{drift_50:.1f} cm",
                    "drift_100m": f"{drift_100:.1f} cm",
                }
            )
        return rows
    except Exception as error:
        logger.warning("Could not compute seat drift table: %s", error)
        return []


def cartridge_ammo(cartridge: Cartridge) -> pbc.Ammo:
    table = getattr(pbc, f"Table{cartridge.drag_table}", pbc.TableG1)
    dm = pbc.DragModel(
        bc=cartridge.ballistic_coefficient,
        drag_table=table,
        weight=Weight.Gram(cartridge.bullet_weight_g),
        diameter=Distance.Millimeter(cartridge.bullet_diameter_mm),
    )
    return pbc.Ammo(dm, Velocity.MPS(cartridge.muzzle_velocity_mps))


def ground_calculator(launch_height_m: float) -> pbc.Calculator:
    # A coarser integration step keeps these multi-shot plots near 1 s while
    # changing impact distances by less than 0.1 %. Altitudes are in feet.
    return pbc.Calculator(
        config=pbc.BaseEngineConfigDict(
            cMinimumAltitude=-((launch_height_m + 10.0) * 100.0 / 30.48),
            cStepMultiplier=10.0,
        )
    )


def fire_to_ground(
    calc: pbc.Calculator,
    ammo: pbc.Ammo,
    angle_deg: float,
    launch_height_m: float,
    max_range_m: float,
    step_m: float,
    wind_speed_kmh: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fire from (0, launch height) to y = 0.

    Returns x, y (m), energy (J), velocity (m/s) and impact angle (deg).
    """
    shot = pbc.Shot(
        weapon=pbc.Weapon(),
        ammo=ammo,
        relative_angle=Angular.Degree(angle_deg),
        winds=crosswind(wind_speed_kmh),
    )
    hit = calc.fire(
        shot,
        trajectory_range=Distance.Meter(max_range_m),
        trajectory_step=Distance.Meter(step_m),
        raise_range_error=False,
    )
    xs = np.array([r.distance >> Distance.Meter for r in hit.records])
    ys = np.array([r.height >> Distance.Meter for r in hit.records]) + launch_height_m
    slopes = np.array([r.angle >> Angular.Degree for r in hit.records])
    energies = np.array([r.energy >> Energy.Joule for r in hit.records])
    velocities = np.array([r.velocity >> Velocity.MPS for r in hit.records])
    impact_angle = float(slopes[-1])
    # Stop at the first return to the ground after the bullet has risen above it
    above = np.flatnonzero(ys > 0.0)
    below = np.flatnonzero(ys[above[0]:] <= 0.0) if above.size else np.array([])
    if below.size:
        i = int(above[0] + below[0])
        fraction = ys[i - 1] / (ys[i - 1] - ys[i])
        impact = float(xs[i - 1] + fraction * (xs[i] - xs[i - 1]))
        impact_angle = float(slopes[i - 1] + fraction * (slopes[i] - slopes[i - 1]))
        xs = np.append(xs[:i], impact)
        ys = np.append(ys[:i], 0.0)
        energies = np.append(
            energies[:i], energies[i - 1] + fraction * (energies[i] - energies[i - 1])
        )
        velocities = np.append(
            velocities[:i],
            velocities[i - 1] + fraction * (velocities[i] - velocities[i - 1]),
        )
    return xs, ys, energies, velocities, impact_angle


def crosswind(wind_speed_kmh: float) -> list[pbc.Wind] | None:
    """Full 90 degree crosswind from the side, as used by the seat forecast."""
    if wind_speed_kmh <= 0:
        return None
    return [
        pbc.Wind(
            velocity=Velocity.KMH(wind_speed_kmh),
            direction_from=Angular.Degree(90),
        )
    ]


@functools.lru_cache(maxsize=32)
def compute_angle_trajectories(
    cartridge: Cartridge,
    angles_deg: tuple[float, ...] = ANGLE_TRAJECTORY_DEGREES,
    launch_height_m: float = ANGLE_TRAJECTORY_LAUNCH_HEIGHT_M,
    wind_speed_kmh: float = 0.0,
) -> tuple[AngleTrajectory, ...]:
    """Trajectories with drag and wind, fired from (0, launch height) until ground impact."""
    calc = ground_calculator(launch_height_m)
    ammo = cartridge_ammo(cartridge)
    trajectories = []
    for angle in angles_deg:
        xs, ys, energies, velocities, impact_angle = fire_to_ground(
            calc, ammo, angle, launch_height_m, 50_000, 10, wind_speed_kmh
        )
        trajectories.append(
            AngleTrajectory(
                angle_deg=float(angle),
                distances_m=xs,
                heights_m=ys,
                energies_j=energies,
                velocities_mps=velocities,
                impact_distance_m=float(xs[-1]),
                impact_angle_deg=abs(impact_angle),
                apex_height_m=float(ys.max()),
                impact_energy_j=float(energies[-1]),
                impact_velocity_mps=float(velocities[-1]),
            )
        )
    return tuple(trajectories)


@functools.lru_cache(maxsize=64)
def compute_seat_shots(
    cartridge: Cartridge,
    seat_height_m: float = DEFAULT_SEAT_HEIGHT_M,
    wind_speed_kmh: float = 0.0,
) -> tuple[SeatShot, ...]:
    """Shots from a raised seat, from horizontal down in 1 degree steps.

    Stops after the first shot whose ground impact angle reaches the ricochet
    threshold; that shot lands at the maximum safe distance.
    """
    calc = ground_calculator(seat_height_m)
    ammo = cartridge_ammo(cartridge)
    shots = []
    angle = 0.0
    while True:
        if angle < 0:
            # Bullet drop is negligible over these short distances
            max_range = 1.5 * seat_height_m / math.tan(math.radians(-angle)) + 2.0
        else:
            max_range = 5_000.0
        step = max_range / 60.0 if angle < 0 else 2.0
        xs, ys, _, _, impact_angle = fire_to_ground(
            calc, ammo, angle, seat_height_m, max_range, step, wind_speed_kmh
        )
        shot = SeatShot(
            angle_deg=float(angle),
            distances_m=xs,
            heights_m=ys,
            impact_distance_m=float(xs[-1]),
            impact_angle_deg=abs(impact_angle),
        )
        shots.append(shot)
        if shot.impact_angle_deg >= RICOCHET_ANGLE_DEG or angle <= -89.0:
            break
        angle -= SEAT_SHOT_STEP_DEG
    return tuple(shots)


def max_safe_shot_index(shots: tuple[SeatShot, ...]) -> int | None:
    """Index of the shot that first reaches the ricochet threshold; its impact is the safe limit."""
    for i, shot in enumerate(shots):
        if shot.impact_angle_deg >= RICOCHET_ANGLE_DEG:
            return i
    return None


def compute_trajectory(
    cartridge: Cartridge,
    wind_speed_kmh: float = 0.0,
    max_distance_m: float = 300.0,
    step_m: float = 1.0,
) -> BallisticResult:
    """Calculate ballistic trajectory using py-ballisticcalc."""
    calc = pbc.Calculator()
    ammo = cartridge_ammo(cartridge)

    weapon_base = pbc.Weapon(
        sight_height=Distance.Centimeter(cartridge.sight_height_cm)
    )
    base_zero = calc.zero_angle(
        pbc.Shot(weapon=weapon_base, ammo=ammo),
        Distance.Meter(cartridge.zero_distance_m),
    )
    zero_offset_rad = math.atan(
        (cartridge.zero_height_cm / 100.0) / cartridge.zero_distance_m
    )
    target_elevation = base_zero + Angular.Radian(zero_offset_rad)
    weapon = pbc.Weapon(
        sight_height=Distance.Centimeter(cartridge.sight_height_cm),
        zero_elevation=target_elevation,
    )

    winds = []
    if wind_speed_kmh > 0:
        # Full 90 degree crosswind from the side
        winds.append(
            pbc.Wind(
                velocity=Velocity.KMH(wind_speed_kmh),
                direction_from=Angular.Degree(90),
            )
        )

    shot = pbc.Shot(weapon=weapon, ammo=ammo, winds=winds if winds else None)
    hit_result = calc.fire(
        shot,
        trajectory_range=Distance.Meter(max_distance_m),
        trajectory_step=Distance.Meter(step_m),
    )

    records = hit_result.records
    distances = np.array([r.distance >> Distance.Meter for r in records])
    heights_cm = np.array([r.height >> Distance.Centimeter for r in records])
    velocities_mps = np.array([r.velocity >> Velocity.MPS for r in records])
    energies_j = np.array([r.energy >> Energy.Joule for r in records])
    windages_cm = np.array([r.windage >> Distance.Centimeter for r in records])

    # GEE (Günstigste Einschießentfernung / Most Recommended Distance):
    # Second zero crossing where trajectory drops back to 0 cm after 110 m
    mask = distances > 110.0
    if np.any(mask):
        gee_idx = np.abs(heights_cm[mask]).argmin()
        gee_distance_m = float(distances[mask][gee_idx])
    else:
        gee_distance_m = float(cartridge.zero_distance_m)

    idx_100 = int(np.abs(distances - 100.0).argmin())
    idx_200 = int(np.abs(distances - 200.0).argmin())
    idx_300 = int(np.abs(distances - 300.0).argmin())

    max_idx = int(np.argmax(heights_cm))
    max_height_cm = float(heights_cm[max_idx])
    max_height_distance_m = float(distances[max_idx])

    return BallisticResult(
        distances=distances,
        heights_cm=heights_cm,
        velocities_mps=velocities_mps,
        energies_j=energies_j,
        windages_cm=windages_cm,
        gee_distance_m=gee_distance_m,
        max_height_cm=max_height_cm,
        max_height_distance_m=max_height_distance_m,
        e0_j=float(energies_j[0]),
        e100_j=float(energies_j[idx_100]),
        v0_mps=float(velocities_mps[0]),
        v100_mps=float(velocities_mps[idx_100]),
        wind_drift_100m_cm=float(windages_cm[idx_100]),
        wind_drift_200m_cm=float(windages_cm[idx_200]),
        wind_drift_300m_cm=float(windages_cm[idx_300]),
    )


def generate_ballistics_plot_svg(
    cartridge: Cartridge,
    result: BallisticResult,
    wind_speed_kmh: float = 0.0,
    language: str = i18n.DEFAULT_LANGUAGE,
) -> str:
    """Generate multi-panel ballistic curves matching the reference design."""
    translate = i18n.default_catalogue().translate
    with plt.rc_context({"svg.fonttype": "none"}):
        fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(10, 13))

        for ax in (ax1, ax2, ax3, ax4):
            if ax is not ax1:
                ax.sharex(ax1)
            if ax is not ax4:
                ax.tick_params(labelbottom=False)
            ax.set_xlim(0, 300)
            ax.axvline(100, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
            ax.axvline(200, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

        # Plot 1: Trajectory (Height deviation from line of sight)
        ax1.plot(
            result.distances,
            result.heights_cm,
            color="darkgreen",
            lw=2,
            label=translate(
                language, "ballistics.plot.trajectory",
                height=f"{cartridge.zero_height_cm:.1f}",
                distance=f"{cartridge.zero_distance_m:.0f}",
            ),
        )
        ax1.axhline(
            0, color="black", linestyle="--", linewidth=0.8,
            label=translate(language, "ballistics.plot.line_of_sight"),
        )
        ax1.axhline(
            4,
            color="firebrick",
            linestyle="--",
            linewidth=0.9,
            alpha=0.8,
            label=translate(language, "ballistics.plot.limit"),
        )
        ax1.plot(
            100,
            cartridge.zero_height_cm,
            "ro",
            label=translate(
                language, "ballistics.plot.target",
                height=f"{cartridge.zero_height_cm:.1f}",
            ),
        )
        ax1.axvline(
            result.gee_distance_m,
            color="orange",
            linestyle="--",
            label=translate(
                language, "ballistics.plot.gee", distance=f"{result.gee_distance_m:.0f}"
            ),
        )
        ax1.set_ylabel(translate(language, "ballistics.plot.trajectory_axis"), fontsize=11)
        ax1.set_title(
            translate(language, "ballistics.plot.title", cartridge=cartridge.name),
            fontsize=13,
            fontweight="bold",
        )
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="lower left")

        # Plot 2: Side wind drift (horizontal deflection)
        wind_label = (
            translate(language, "ballistics.plot.wind", speed=f"{wind_speed_kmh:.1f}")
            if wind_speed_kmh > 0
            else translate(language, "ballistics.plot.no_wind")
        )
        ax2.plot(
            result.distances,
            result.windages_cm,
            color="darkcyan",
            lw=2,
            label=wind_label,
        )
        ax2.set_ylabel(translate(language, "ballistics.plot.wind_axis"), fontsize=11)
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="upper left")

        # Plot 3: Bullet velocity
        ax3.plot(
            result.distances,
            result.velocities_mps,
            color="blue",
            lw=2,
            label=translate(language, "ballistics.velocity"),
        )
        ax3.set_ylabel(translate(language, "ballistics.plot.velocity_axis"), fontsize=11)
        ax3.grid(True, linestyle=":", alpha=0.6)
        ax3.legend(loc="upper right")

        # Plot 4: Kinetic energy
        ax4.plot(
            result.distances,
            result.energies_j,
            color="crimson",
            lw=2,
            label=translate(language, "ballistics.plot.kinetic"),
        )
        ax4.axhline(
            2000,
            color="purple",
            linestyle="--",
            linewidth=1.2,
            label=translate(language, "ballistics.plot.minimum"),
        )
        ax4.set_xlabel(translate(language, "ballistics.plot.distance_axis"), fontsize=12)
        ax4.set_ylabel(translate(language, "ballistics.plot.energy_axis"), fontsize=11)
        ax4.grid(True, linestyle=":", alpha=0.6)
        ax4.legend(loc="upper right")

        return figure_to_responsive_svg(fig)


def generate_angle_plot_svg(
    cartridge: Cartridge,
    language: str = i18n.DEFAULT_LANGUAGE,
    wind_speed_kmh: float = 0.0,
) -> str:
    """Trajectories, velocity and energy for launch angles from 1 m above the ground."""
    translate = i18n.default_catalogue().translate
    with plt.rc_context({"svg.fonttype": "none"}):
        fig, (ax5, ax_vel, ax6) = plt.subplots(3, 1, figsize=(10, 17))
        ax_vel.sharex(ax5)
        ax6.sharex(ax5)
        ax5.tick_params(labelbottom=False)
        ax_vel.tick_params(labelbottom=False)

        # Plot 5: Trajectories at several launch angles from 1 m above ground
        angle_trajectories = compute_angle_trajectories(cartridge, wind_speed_kmh=wind_speed_kmh)
        cmap = plt.get_cmap("viridis")
        for i, trajectory in enumerate(angle_trajectories):
            color = cmap(i / max(len(angle_trajectories) - 1, 1))
            ax5.plot(
                trajectory.distances_m,
                trajectory.heights_m,
                color=color,
                lw=1.8,
                label=translate(
                    language,
                    "ballistics.plot.angle",
                    angle=f"{trajectory.angle_deg:.0f}",
                    distance=f"{trajectory.impact_distance_m:.0f}",
                    impact=f"{trajectory.impact_angle_deg:.1f}",
                    energy=f"{trajectory.impact_energy_j:.0f}",
                ),
            )
            ax5.plot(trajectory.impact_distance_m, 0.0, "v", color=color, ms=6)
            ax_vel.plot(
                trajectory.distances_m, trajectory.velocities_mps, color=color, lw=1.8
            )
            ax_vel.plot(
                trajectory.impact_distance_m, trajectory.impact_velocity_mps, "v",
                color=color, ms=6,
            )
            ax6.plot(trajectory.distances_m, trajectory.energies_j, color=color, lw=1.8)
            ax6.plot(
                trajectory.impact_distance_m, trajectory.impact_energy_j, "v",
                color=color, ms=6,
            )
        ax5.axhline(
            0, color="saddlebrown", linewidth=1.2,
            label=translate(language, "ballistics.plot.ground"),
        )
        ax5.plot(
            0.0,
            ANGLE_TRAJECTORY_LAUNCH_HEIGHT_M,
            "ko",
            ms=5,
            label=translate(
                language,
                "ballistics.plot.launch",
                height=f"{ANGLE_TRAJECTORY_LAUNCH_HEIGHT_M:.0f}",
            ),
        )
        farthest = max(angle_trajectories, key=lambda t: t.impact_distance_m)
        max_range = farthest.impact_distance_m
        max_apex = max(t.apex_height_m for t in angle_trajectories)
        ax5.set_xlim(0, max_range * 1.05)
        ax5.set_ylim(-max_apex * 0.02, max_apex * 1.08)
        ax5.annotate(
            translate(
                language,
                "ballistics.plot.max_impact",
                distance=f"{max_range:.0f}",
                angle=f"{farthest.angle_deg:.0f}",
                energy=f"{farthest.impact_energy_j:.0f}",
            ),
            (max_range, 0.0),
            xytext=(0.98, 0.95),
            textcoords="axes fraction",
            ha="right",
            va="top",
            fontsize=11,
            fontweight="bold",
            bbox={"boxstyle": "round", "fc": "white", "ec": "gray", "alpha": 0.9},
            arrowprops={"arrowstyle": "->", "color": "gray", "lw": 1.0},
        )
        ax5.set_title(
            translate(language, "ballistics.plot.angles_title"),
            fontsize=12,
            fontweight="bold",
        )
        ax5.set_ylabel(translate(language, "ballistics.plot.height_axis"), fontsize=11)
        ax5.grid(True, linestyle=":", alpha=0.6)

        # Plot 6: Velocity along the same trajectories
        ax_vel.set_title(
            translate(language, "ballistics.plot.angles_velocity_title"),
            fontsize=12,
            fontweight="bold",
        )
        ax_vel.set_ylabel(translate(language, "ballistics.plot.velocity_axis"), fontsize=11)
        ax_vel.set_ylim(0, max(t.velocities_mps.max() for t in angle_trajectories) * 1.05)
        ax_vel.grid(True, linestyle=":", alpha=0.6)

        # Plot 7: Energy along the same trajectories, log scale keeps the tail readable
        ax6.set_yscale("log")
        ax6.set_title(
            translate(language, "ballistics.plot.angles_energy_title"),
            fontsize=12,
            fontweight="bold",
        )
        ax6.set_xlabel(translate(language, "ballistics.plot.distance_axis"), fontsize=12)
        ax6.set_ylabel(
            translate(language, "ballistics.plot.energy_log_axis"), fontsize=11
        )
        ax6.grid(True, which="both", linestyle=":", alpha=0.6)
        ax6.axhline(
            AIR_RIFLE_HARM_LIMIT_J,
            color="firebrick",
            linestyle="--",
            linewidth=1.2,
            label=translate(
                language,
                "ballistics.plot.air_rifle_limit",
                energy=f"{AIR_RIFLE_HARM_LIMIT_J:g}",
            ),
        )
        handles, labels = ax5.get_legend_handles_labels()
        extra_handles, extra_labels = ax6.get_legend_handles_labels()
        handles += extra_handles
        labels += extra_labels
        ax6.legend(
            handles, labels,
            loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9,
        )

        return figure_to_responsive_svg(fig)


RICOCHET_BOUNCE_DEGREES = tuple(range(1, 21))
# The first flight is fired horizontally from this height above the ground
RICOCHET_SHOT_HEIGHT_M = 1.0


@dataclass(frozen=True)
class RicochetChain:
    bounce_angle_deg: float
    distances_m: np.ndarray
    heights_m: np.ndarray
    energies_j: np.ndarray
    velocities_mps: np.ndarray
    first_impact_distance_m: float
    first_impact_angle_deg: float
    first_impact_energy_j: float
    end_distance_m: float
    end_impact_angle_deg: float
    end_energy_j: float
    rebounded: bool


@functools.lru_cache(maxsize=16)
def compute_ricochet_trajectories(
    cartridge: Cartridge,
    wind_speed_kmh: float = 0.0,
    angles_deg: tuple[float, ...] = RICOCHET_BOUNCE_DEGREES,
) -> tuple[float, tuple[RicochetChain, ...]]:
    """A horizontal shot from 1 m, a ricochet at its first ground impact, ending at the next impact.

    The ricochet leaves the ground at each bounce angle with the first impact speed,
    so only air drag removes energy. If the ricochet never rises off the ground,
    the chain ends at the first impact.
    """
    ammo = cartridge_ammo(cartridge)
    calc = ground_calculator(0.0)
    xs, ys, es, vs, impact_angle = fire_to_ground(
        ground_calculator(RICOCHET_SHOT_HEIGHT_M),
        ammo,
        0.0,
        RICOCHET_SHOT_HEIGHT_M,
        50_000,
        10,
        wind_speed_kmh,
    )
    first_speed = float(vs[-1])
    first_distance = float(xs[-1])
    first_energy = float(es[-1])
    first_angle = abs(impact_angle)
    chains = []
    for angle in angles_deg:
        bxs, bys, bes, bvs, bangle = fire_to_ground(
            calc,
            cartridge_ammo(dataclasses.replace(cartridge, muzzle_velocity_mps=first_speed)),
            angle,
            0.0,
            10_000,
            10,
            wind_speed_kmh,
        )
        rebounded = bool(np.any(bys > 0.0))
        if rebounded:
            chain_xs = np.concatenate([xs, bxs + first_distance])
            chain_ys = np.concatenate([ys, bys])
            chain_es = np.concatenate([es, bes])
            chain_vs = np.concatenate([vs, bvs])
            end_distance = first_distance + float(bxs[-1])
            end_angle = abs(bangle)
            end_energy = float(bes[-1])
        else:
            chain_xs, chain_ys, chain_es, chain_vs = xs, ys, es, vs
            end_distance, end_angle, end_energy = first_distance, first_angle, first_energy
        chains.append(
            RicochetChain(
                bounce_angle_deg=float(angle),
                distances_m=chain_xs,
                heights_m=chain_ys,
                energies_j=chain_es,
                velocities_mps=chain_vs,
                first_impact_distance_m=first_distance,
                first_impact_angle_deg=first_angle,
                first_impact_energy_j=first_energy,
                end_distance_m=end_distance,
                end_impact_angle_deg=end_angle,
                end_energy_j=end_energy,
                rebounded=rebounded,
            )
        )
    return first_speed, tuple(chains)


def generate_ricochet_plot_svg(
    cartridge: Cartridge,
    language: str = i18n.DEFAULT_LANGUAGE,
    wind_speed_kmh: float = 0.0,
) -> str:
    """Trajectory, velocity and energy of each ricochet chain, ending at the next impact."""
    translate = i18n.default_catalogue().translate
    first_speed, chains = compute_ricochet_trajectories(cartridge, wind_speed_kmh)
    cmap = plt.get_cmap("viridis")
    with plt.rc_context({"svg.fonttype": "none"}):
        fig, (ax_t, ax_v, ax_e) = plt.subplots(3, 1, figsize=(10, 15))
        ax_v.sharex(ax_t)
        ax_e.sharex(ax_t)
        ax_t.tick_params(labelbottom=False)
        ax_v.tick_params(labelbottom=False)

        ax_t.axhline(
            0, color="saddlebrown", linewidth=1.2,
            label=translate(language, "ballistics.plot.ground"),
        )
        for i, chain in enumerate(chains):
            color = cmap(i / max(len(chains) - 1, 1))
            label = translate(
                language,
                "ballistics.ricochet.chain",
                angle=f"{chain.bounce_angle_deg:.0f}",
                distance=f"{chain.end_distance_m:.0f}",
                impact=f"{chain.end_impact_angle_deg:.1f}",
                energy=f"{chain.end_energy_j:.0f}",
            )
            ax_t.plot(chain.distances_m, chain.heights_m, color=color, lw=1.4, label=label)
            ax_t.plot(chain.first_impact_distance_m, 0.0, "o", color=color, ms=4)
            ax_t.plot(chain.end_distance_m, 0.0, "v", color=color, ms=6)
            ax_v.plot(chain.distances_m, chain.velocities_mps, color=color, lw=1.4)
            ax_e.plot(chain.distances_m, chain.energies_j, color=color, lw=1.4)

        max_range = max(c.end_distance_m for c in chains)
        max_height = max(c.heights_m.max() for c in chains)
        ax_t.set_xlim(0, max_range * 1.05)
        ax_t.set_ylim(-0.05 * max_height, max_height * 1.1)
        ax_t.set_title(
            translate(language, "ballistics.ricochet.title", speed=f"{first_speed:.0f}"),
            fontsize=12, fontweight="bold",
        )
        ax_t.set_ylabel(translate(language, "ballistics.plot.height_axis"), fontsize=11)
        ax_t.grid(True, linestyle=":", alpha=0.6)
        ax_t.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)

        ax_v.set_title(
            translate(language, "ballistics.ricochet.velocity_title"),
            fontsize=12, fontweight="bold",
        )
        ax_v.set_ylabel(translate(language, "ballistics.plot.velocity_axis"), fontsize=11)
        ax_v.set_ylim(0, first_speed * 1.05)
        ax_v.grid(True, linestyle=":", alpha=0.6)

        ax_e.set_yscale("log")
        ax_e.set_title(
            translate(language, "ballistics.ricochet.energy_title"),
            fontsize=12, fontweight="bold",
        )
        ax_e.set_xlabel(translate(language, "ballistics.plot.distance_axis"), fontsize=12)
        ax_e.set_ylabel(translate(language, "ballistics.plot.energy_log_axis"), fontsize=11)
        ax_e.axhline(
            AIR_RIFLE_HARM_LIMIT_J,
            color="firebrick",
            linestyle="--",
            linewidth=1.2,
            label=translate(
                language,
                "ballistics.plot.air_rifle_limit",
                energy=f"{AIR_RIFLE_HARM_LIMIT_J:g}",
            ),
        )
        ax_e.grid(True, which="both", linestyle=":", alpha=0.6)
        ax_e.legend(loc="upper right", fontsize=9)
        return figure_to_responsive_svg(fig)


def figure_to_responsive_svg(fig, tight_layout: bool = True) -> str:
    if tight_layout:
        fig.tight_layout()
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    plt.close(fig)
    svg_text = buffer.getvalue()
    # Make SVG responsive while preserving aspect ratio
    svg_text = re.sub(r'width="[^"]+"', 'width="100%"', svg_text, count=1)
    svg_text = re.sub(r'height="[^"]+"', 'height="auto"', svg_text, count=1)
    return svg_text


def spread_label_positions(xs: list[float], min_gap: float, lo: float, hi: float) -> list[float]:
    """Spread sorted x positions so neighbouring labels keep a minimum gap."""
    positions = []
    for x in xs:
        positions.append(max(x, positions[-1] + min_gap) if positions else max(x, lo))
    for i in range(len(positions) - 1, -1, -1):
        limit = hi if i == len(positions) - 1 else positions[i + 1] - min_gap
        positions[i] = min(positions[i], limit)
    return positions


def generate_seat_shot_plot_svg(
    cartridge: Cartridge,
    seat_height_m: float = DEFAULT_SEAT_HEIGHT_M,
    language: str = i18n.DEFAULT_LANGUAGE,
    wind_speed_kmh: float = 0.0,
) -> str:
    """Plot shots from a raised seat with their ground impact angles."""
    translate = i18n.default_catalogue().translate
    shots = compute_seat_shots(cartridge, float(seat_height_m), wind_speed_kmh=wind_speed_kmh)
    safe_index = max_safe_shot_index(shots)
    cmap = plt.get_cmap("plasma")
    colors = [cmap(0.85 * i / max(len(shots) - 1, 1)) for i in range(len(shots))]

    # Steep shots land within metres, a horizontal shot hundreds of metres away:
    # show far impacts in a narrow second panel instead of compressing the rest.
    near_impacts = [s.impact_distance_m for s in shots if s.angle_deg < 0]
    split = max(near_impacts) * 1.15 if near_impacts else None
    far = [i for i, s in enumerate(shots) if split and s.impact_distance_m > split * 1.5]
    label_y = -0.2 * seat_height_m

    with plt.rc_context({"svg.fonttype": "none"}):
        if far:
            fig, (ax, ax_far) = plt.subplots(
                1, 2, figsize=(10, 6), sharey=True,
                gridspec_kw={"width_ratios": [4, 1], "wspace": 0.06},
            )
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax_far = None
        axes = [ax] if ax_far is None else [ax, ax_far]
        near_limit = split if far else max(s.impact_distance_m for s in shots) * 1.08
        ax.set_xlim(0, near_limit)
        if ax_far is not None:
            far_min = min(shots[i].impact_distance_m for i in far)
            far_max = max(shots[i].impact_distance_m for i in far)
            ax_far.set_xlim(max(near_limit, far_min * 0.6), far_max * 1.06)

        for i, shot in enumerate(shots):
            bold = i == safe_index
            label = translate(
                language,
                "ballistics.plot.seat_shot",
                angle=f"{shot.angle_deg:.0f}",
                impact=f"{shot.impact_angle_deg:.1f}",
                distance=f"{shot.impact_distance_m:.1f}",
            )
            if bold:
                label += " – " + translate(
                    language,
                    "ballistics.plot.seat_safe_legend",
                )
            for target in axes:
                target.plot(
                    shot.distances_m,
                    shot.heights_m,
                    color=colors[i],
                    lw=4.0 if bold else 1.4,
                    zorder=3 if bold else 2,
                    label=label if target is ax else None,
                )
                target.plot(
                    shot.impact_distance_m, 0.0, "v",
                    color=colors[i], ms=7 if bold else 5, zorder=4,
                )

        for target in axes:
            left, right = target.get_xlim()
            members = [
                i for i, s in enumerate(shots)
                if left <= s.impact_distance_m <= right
            ]
            members.sort(key=lambda i: shots[i].impact_distance_m)
            width = right - left
            gap = 0.07 * width if target is ax else 0.3 * width
            positions = spread_label_positions(
                [shots[i].impact_distance_m for i in members],
                gap, left + 0.02 * width, right - 0.02 * width,
            )
            for i, x_label in zip(members, positions):
                bold = i == safe_index
                target.annotate(
                    f"{shots[i].impact_angle_deg:.1f}°",
                    (shots[i].impact_distance_m, 0.0),
                    xytext=(x_label, label_y),
                    textcoords="data",
                    ha="center",
                    va="top",
                    fontsize=9 if bold else 8,
                    fontweight="bold" if bold else "normal",
                    color=colors[i],
                    arrowprops={"arrowstyle": "-", "color": colors[i], "lw": 0.7},
                )
            target.axhline(
                0, color="saddlebrown", linewidth=1.2,
                label=translate(language, "ballistics.plot.ground")
                if target is ax else None,
            )
            target.grid(True, linestyle=":", alpha=0.6)

        ax.plot(
            0.0, seat_height_m, "ks", ms=7, clip_on=False, zorder=5,
            label=translate(
                language, "ballistics.plot.seat", height=f"{seat_height_m:g}"
            ),
        )
        if safe_index is not None:
            safe = shots[safe_index]
            ax.annotate(
                translate(
                    language,
                    "ballistics.plot.max_safe",
                    distance=f"{safe.impact_distance_m:.1f}",
                    impact=f"{safe.impact_angle_deg:.1f}",
                ),
                (safe.impact_distance_m, 0.0),
                xytext=(0.98, 0.95),
                textcoords="axes fraction",
                ha="right",
                va="top",
                fontsize=11,
                fontweight="bold",
                bbox={"boxstyle": "round", "fc": "white", "ec": "gray", "alpha": 0.9},
                arrowprops={"arrowstyle": "->", "color": "gray", "lw": 1.0},
            )
        ax.set_ylim(-0.45 * seat_height_m, seat_height_m * 1.3)
        if ax_far is not None:
            ax.spines["right"].set_visible(False)
            ax_far.spines["left"].set_visible(False)
            ax_far.tick_params(left=False)
            marks = {"marker": [(-1, -1.5), (1, 1.5)], "markersize": 10,
                     "linestyle": "none", "color": "k", "mec": "k",
                     "mew": 1, "clip_on": False}
            ax.plot([1, 1], [0, 1], transform=ax.transAxes, **marks)
            ax_far.plot([0, 0], [0, 1], transform=ax_far.transAxes, **marks)
        fig.suptitle(
            translate(
                language, "ballistics.plot.seat_title", height=f"{seat_height_m:g}"
            ),
            fontsize=12,
            fontweight="bold",
        )
        fig.supxlabel(translate(language, "ballistics.plot.distance_axis"), fontsize=12)
        ax.set_ylabel(translate(language, "ballistics.plot.height_axis"), fontsize=11)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0),
            ncol=2, fontsize=9,
        )
        return figure_to_responsive_svg(fig, tight_layout=False)


async def build_ballistics_page(language: str = i18n.DEFAULT_LANGUAGE) -> None:
    """Build the ballistics web page in NiceGUI."""
    translate = i18n.default_catalogue().translate
    cartridges = load_cartridges()
    cartridge_by_id = {c.id: c for c in cartridges}
    default_cartridge = cartridges[0]

    state = {
        "selected_cartridge_id": default_cartridge.id,
        "forecast_hours": 5,
        "wind_speed_kmh": 0.0,
        "seat_count": 0,
        "seat_height_m": DEFAULT_SEAT_HEIGHT_M,
        "svg": "",
        "result": None,
    }

    # Fetch initial wind in background
    wind_speed, seats = await run.io_bound(get_max_seat_wind, state["forecast_hours"])
    state["wind_speed_kmh"] = wind_speed
    state["seat_count"] = seats

    with ui.column().classes("w-full max-w-4xl mx-auto p-4 sm:p-6 gap-6"):
        with ui.column().classes("w-full gap-1"):
            ui.label(translate(language, "ballistics.title")).classes(
                "text-2xl font-semibold"
            )
            ui.label(translate(language, "ballistics.description")).classes(
                "text-sm text-gray-600"
            )

        # Controls
        with ui.card().classes("w-full gap-4"):
            with ui.row().classes("w-full items-center gap-4 flex-wrap"):
                cartridge_options = {c.id: c.name for c in cartridges}
                cartridge_select = (
                    ui.select(
                        options=cartridge_options,
                        value=state["selected_cartridge_id"],
                        label=translate(language, "ballistics.cartridge"),
                        with_input=True,
                    )
                    .classes("flex-grow min-w-72")
                    .props("use-input fill-input hide-selected")
                    .mark("ballistics-cartridge-select")
                )

                hours_input = (
                    ui.number(
                        label=translate(language, "ballistics.wind_horizon"),
                        value=state["forecast_hours"],
                        min=1,
                        max=24,
                        step=1,
                    )
                    .classes("w-44")
                    .mark("ballistics-hours-input")
                )

        metrics_container = ui.row().classes("w-full gap-4 flex-wrap")
        tile_classes = "w-full p-2 sm:p-4 gap-2 overflow-hidden"
        plot_container = ui.card().classes(tile_classes)
        angle_container = ui.card().classes(tile_classes)
        with ui.card().classes(tile_classes):
            ui.label(translate(language, "ballistics.tile.seat")).classes(
                "text-lg font-semibold"
            )
            seat_height_input = (
                ui.number(
                    label=translate(language, "ballistics.seat_height"),
                    value=state["seat_height_m"],
                    min=MIN_SEAT_HEIGHT_M,
                    max=MAX_SEAT_HEIGHT_M,
                    step=0.5,
                )
                .classes("w-44")
                .mark("ballistics-seat-height-input")
            )
            seat_plot_container = ui.column().classes("w-full")
        ricochet_container = ui.card().classes(tile_classes)
        table_container = ui.column().classes("w-full gap-6")

        async def update_seat_plot() -> None:
            cartridge = cartridge_by_id.get(
                state["selected_cartridge_id"], default_cartridge
            )
            svg_content = await run.cpu_bound(
                generate_seat_shot_plot_svg,
                cartridge,
                state["seat_height_m"],
                language,
                state["wind_speed_kmh"],
            )
            seat_plot_container.clear()
            with seat_plot_container:
                ui.html(svg_content).classes("w-full block").mark(
                    "ballistics-seat-svg"
                )

        async def update_view() -> None:
            cartridge = cartridge_by_id.get(
                state["selected_cartridge_id"], default_cartridge
            )
            wind_speed = state["wind_speed_kmh"]

            result = await run.cpu_bound(compute_trajectory, cartridge, wind_speed)
            state["result"] = result
            svg_content = await run.cpu_bound(
                generate_ballistics_plot_svg, cartridge, result, wind_speed, language
            )
            state["svg"] = svg_content

            # Render metrics
            metrics_container.clear()
            with metrics_container:
                with ui.card().classes("flex-1 min-w-44 p-3"):
                    ui.label(translate(language, "ballistics.muzzle_energy")).classes(
                        "text-xs text-gray-500 uppercase"
                    )
                    ui.label(f"{result.e0_j:.0f} J").classes("text-xl font-bold")
                    ui.label(
                        f"v0: {result.v0_mps:.0f} m/s · {cartridge.bullet_weight_g:.1f} g"
                    ).classes("text-xs text-gray-600")

                with ui.card().classes("flex-1 min-w-44 p-3"):
                    ui.label(translate(language, "ballistics.energy_100")).classes(
                        "text-xs text-gray-500 uppercase"
                    )
                    ui.label(f"{result.e100_j:.0f} J").classes("text-xl font-bold")
                    ui.label(f"v100: {result.v100_mps:.0f} m/s").classes(
                        "text-xs text-gray-600"
                    )

                with ui.card().classes("flex-1 min-w-44 p-3"):
                    ui.label("GEE / MRD").classes("text-xs text-gray-500 uppercase")
                    ui.label(f"~{result.gee_distance_m:.0f} m").classes(
                        "text-xl font-bold text-orange-600"
                    )
                    ui.label(f"+{cartridge.zero_height_cm:.1f} cm @ 100 m").classes(
                        "text-xs text-gray-600"
                    )

                with ui.card().classes("flex-1 min-w-44 p-3"):
                    ui.label(translate(language, "ballistics.max_height")).classes(
                        "text-xs text-gray-500 uppercase"
                    )
                    ui.label(f"+{result.max_height_cm:.1f} cm").classes(
                        "text-xl font-bold text-emerald-700"
                    )
                    ui.label(f"@ {result.max_height_distance_m:.0f} m").classes(
                        "text-xs text-gray-600"
                    )

                with ui.card().classes("flex-1 min-w-44 p-3"):
                    ui.label(
                        translate(
                            language, "ballistics.max_wind",
                            hours=state["forecast_hours"],
                        )
                    ).classes("text-xs text-gray-500 uppercase")
                    ui.label(f"{wind_speed:.1f} km/h").classes(
                        "text-xl font-bold text-teal-700"
                    )
                    ui.label(
                        translate(language, "ballistics.seats", count=state["seat_count"])
                    ).classes("text-xs text-gray-600")

                with ui.card().classes("flex-1 min-w-44 p-3"):
                    ui.label(translate(language, "ballistics.wind_100_200")).classes(
                        "text-xs text-gray-500 uppercase"
                    )
                    ui.label(
                        f"{result.wind_drift_100m_cm:+.1f} / {result.wind_drift_200m_cm:+.1f} cm"
                    ).classes("text-xl font-bold text-teal-800")
                    ui.label(f"@ 300m: {result.wind_drift_300m_cm:+.1f} cm").classes(
                        "text-xs text-gray-600"
                    )

            # Render Plot
            plot_container.clear()
            with plot_container:
                ui.label(translate(language, "ballistics.tile.sight_line")).classes(
                    "text-lg font-semibold"
                )
                ui.html(svg_content).classes("w-full block").mark("ballistics-svg")

            angle_svg = await run.cpu_bound(
                generate_angle_plot_svg, cartridge, language, wind_speed
            )
            angle_container.clear()
            with angle_container:
                ui.label(translate(language, "ballistics.tile.angles")).classes(
                    "text-lg font-semibold"
                )
                ui.html(angle_svg).classes("w-full block").mark("ballistics-angle-svg")

            await update_seat_plot()

            ricochet_svg = await run.cpu_bound(
                generate_ricochet_plot_svg, cartridge, language, wind_speed
            )
            ricochet_container.clear()
            with ricochet_container:
                ui.label(translate(language, "ballistics.tile.ricochet")).classes(
                    "text-lg font-semibold"
                )
                ui.html(ricochet_svg).classes("w-full block").mark("ballistics-ricochet-svg")

            # Render Table
            table_container.clear()
            with table_container:
                ui.label(translate(language, "ballistics.table")).classes(
                    "text-lg font-semibold"
                )
                table_distances = [0, 50, 100, 150, 200, 250, 300]
                rows = []
                for dist in table_distances:
                    idx = int(np.abs(result.distances - dist).argmin())
                    rows.append(
                        {
                            "distance": f"{dist} m",
                            "trajectory": f"{result.heights_cm[idx]:+.1f} cm",
                            "velocity": f"{result.velocities_mps[idx]:.0f} m/s",
                            "energy": f"{result.energies_j[idx]:.0f} J",
                            "wind_drift": f"{result.windages_cm[idx]:+.1f} cm",
                        }
                    )
                columns = [
                    {
                        "name": "distance",
                        "label": translate(language, "ballistics.distance"),
                        "field": "distance",
                        "align": "center",
                    },
                    {
                        "name": "trajectory",
                        "label": translate(language, "ballistics.trajectory"),
                        "field": "trajectory",
                        "align": "center",
                    },
                    {
                        "name": "velocity",
                        "label": translate(language, "ballistics.velocity"),
                        "field": "velocity",
                        "align": "center",
                    },
                    {
                        "name": "energy",
                        "label": translate(language, "ballistics.energy"),
                        "field": "energy",
                        "align": "center",
                    },
                    {
                        "name": "wind_drift",
                        "label": translate(language, "ballistics.wind_drift"),
                        "field": "wind_drift",
                        "align": "center",
                    },
                ]
                ui.table(columns=columns, rows=rows, row_key="distance").classes(
                    "w-full"
                ).props("flat bordered dense").mark("ballistics-table")

                # Seat wind drift table
                seat_rows = await run.io_bound(
                    compute_seat_drift_table,
                    cartridge,
                    state["forecast_hours"],
                    language=language,
                )
                if seat_rows:
                    ui.label(
                        translate(
                            language, "ballistics.seat_title",
                            hours=state["forecast_hours"],
                        )
                    ).classes("text-lg font-semibold mt-4")
                    seat_columns = [
                        {
                            "name": "seat",
                            "label": translate(language, "ballistics.seat"),
                            "field": "seat",
                            "align": "left",
                        },
                        {
                            "name": "view",
                            "label": translate(language, "ballistics.view"),
                            "field": "view",
                            "align": "center",
                        },
                        {
                            "name": "max_crosswind",
                            "label": translate(language, "ballistics.crosswind"),
                            "field": "max_crosswind",
                            "align": "center",
                        },
                        {
                            "name": "drift_50m",
                            "label": translate(language, "ballistics.drift_50"),
                            "field": "drift_50m",
                            "align": "center",
                        },
                        {
                            "name": "drift_100m",
                            "label": translate(language, "ballistics.drift_100"),
                            "field": "drift_100m",
                            "align": "center",
                        },
                    ]
                    ui.table(
                        columns=seat_columns, rows=seat_rows, row_key="seat"
                    ).classes("w-full").props("flat bordered dense").mark(
                        "ballistics-seat-table"
                    )

        async def on_cartridge_change(event) -> None:
            state["selected_cartridge_id"] = str(event.value)
            cartridge_select.set_options(cartridge_options)
            await update_view()

        def on_cartridge_input(event) -> None:
            query = (
                event.args
                if isinstance(event.args, str)
                else (event.args[0] if event.args else "")
            )
            filtered = filter_cartridges_by_query(cartridge_options, query)
            cartridge_select.set_options(filtered)

        def on_cartridge_popup_show() -> None:
            cartridge_select.set_options(cartridge_options)
            cartridge_select.run_method("updateInputValue", "")

        async def on_hours_change(event) -> None:
            try:
                hours = int(event.value)
                hours = max(hours, 1)
                state["forecast_hours"] = hours
            except (ValueError, TypeError):
                return
            wind_speed, seats = await run.io_bound(
                get_max_seat_wind, state["forecast_hours"]
            )
            state["wind_speed_kmh"] = wind_speed
            state["seat_count"] = seats
            await update_view()

        async def on_seat_height_change(event) -> None:
            try:
                height = float(event.value)
            except (ValueError, TypeError):
                return
            if not math.isfinite(height):
                return
            state["seat_height_m"] = min(
                max(height, MIN_SEAT_HEIGHT_M), MAX_SEAT_HEIGHT_M
            )
            await update_seat_plot()

        cartridge_select.on_value_change(on_cartridge_change)
        cartridge_select.on("input-value", on_cartridge_input)
        cartridge_select.on("popup-show", on_cartridge_popup_show)
        hours_input.on_value_change(on_hours_change)
        seat_height_input.on_value_change(on_seat_height_change)

        await update_view()
