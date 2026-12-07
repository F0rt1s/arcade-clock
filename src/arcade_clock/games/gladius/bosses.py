"""Pure profile-driven boss combat arithmetic for Gladius worlds."""

from __future__ import annotations

import math

from .stages import BossProfile


BOSS_START_S = 40.0
BOSS_DEFEAT_S = 55.0
BOSS_ENTRY_X = 64.0
BOSS_SETTLED_X_OFFSET = 2.0
BOSS_FIRST_IMPACT_S = 43.0
BOSS_IMPACT_GAP_S = 1.5
BOSS_SOURCE_X = (21.0, 9.0, 5.0)
BOSS_VOLLEY_DAMAGE = len(BOSS_SOURCE_X)


def boss_final_volley_damage(profile: BossProfile) -> int:
    """Return the non-zero remainder reserved for the farthest source."""
    total_hp = profile.barrier_hp + profile.core_hp
    remainder = total_hp % BOSS_VOLLEY_DAMAGE
    return remainder or BOSS_VOLLEY_DAMAGE


def boss_final_source_active(profile: BossProfile, source: int) -> bool:
    """Return whether ``source`` participates in the partial final volley."""
    if not 0 <= source < BOSS_VOLLEY_DAMAGE:
        raise IndexError(f"illegal boss source: {source}")
    first_source = BOSS_VOLLEY_DAMAGE - boss_final_volley_damage(profile)
    return source >= first_source


def boss_y_for_geometry(
    hit_y: float,
    patrol_amplitude: float,
    patrol_period_s: float,
    entry_s: float,
    elapsed_s: float,
) -> float:
    """Return boss centre y from scalar state geometry."""
    patrol_s = min(
        BOSS_DEFEAT_S,
        max(BOSS_START_S + entry_s, elapsed_s),
    )
    phase = (patrol_s - (BOSS_START_S + entry_s)) / patrol_period_s
    return hit_y + patrol_amplitude * math.sin(phase * math.tau)


def boss_y_at(profile: BossProfile, elapsed_s: float) -> float:
    """Return the deterministic profile centre, frozen at defeat."""
    return boss_y_for_geometry(
        profile.hit_y,
        profile.patrol_amplitude,
        profile.patrol_period_s,
        profile.entry_s,
        elapsed_s,
    )


def boss_x_at(profile: BossProfile, elapsed_s: float) -> float:
    """Return the profile boss x as it enters from the right."""
    progress = min(
        1.0,
        max(0.0, (elapsed_s - BOSS_START_S) / profile.entry_s),
    )
    settled_x = profile.hit_x - BOSS_SETTLED_X_OFFSET
    return BOSS_ENTRY_X + (settled_x - BOSS_ENTRY_X) * progress


def boss_contains_y(
    profile: BossProfile,
    elapsed_s: float,
    projectile_y: float,
) -> bool:
    """Return whether a projectile y lies in the moving hit region."""
    centre_y = boss_y_at(profile, elapsed_s)
    half_height = profile.hit_height / 2.0
    return centre_y - half_height <= projectile_y <= centre_y + half_height


def boss_source_crossing_s(
    profile: BossProfile,
    source: int,
    projectile_speed: float,
) -> float:
    """Return scalar travel time from a fixed source to the profile hit plane."""
    return (profile.hit_x - BOSS_SOURCE_X[source]) / projectile_speed


def boss_source_travel_ticks(
    profile: BossProfile,
    source: int,
    projectile_speed: float,
    dt: float,
) -> int:
    """Return fixed ticks until a source reaches the profile hit plane."""
    crossing_s = boss_source_crossing_s(profile, source, projectile_speed)
    return max(1, math.ceil(crossing_s / dt - 1e-9))


def boss_attack_cue_count(profile: BossProfile) -> int:
    return len(profile.attack_cues)


def boss_attack_appear_s(profile: BossProfile, cue: int) -> float:
    return profile.attack_cues[cue].appear_s


def boss_attack_lane_count(profile: BossProfile, cue: int) -> int:
    return len(profile.attack_cues[cue].lanes)


def boss_attack_lane(profile: BossProfile, cue: int, lane: int) -> float:
    return profile.attack_cues[cue].lanes[lane]


def boss_reconstruction_volley_count(profile: BossProfile) -> int:
    """Return volleys required by profile HP, including a partial final one."""
    total_hp = profile.barrier_hp + profile.core_hp
    return (total_hp + BOSS_VOLLEY_DAMAGE - 1) // BOSS_VOLLEY_DAMAGE


def boss_reconstruction_impact_s(profile: BossProfile, volley: int) -> float:
    """Return the farthest-source impact for a historical volley."""
    volley_count = boss_reconstruction_volley_count(profile)
    if not 0 <= volley < volley_count:
        raise IndexError(f"illegal boss reconstruction volley: {volley}")
    if volley == volley_count - 1:
        return BOSS_DEFEAT_S
    return BOSS_FIRST_IMPACT_S + volley * BOSS_IMPACT_GAP_S


def boss_barrier_hp_after_hits(profile: BossProfile, hits: int) -> int:
    return max(0, profile.barrier_hp - hits)


def boss_core_hp_after_hits(profile: BossProfile, hits: int) -> int:
    core_hits = max(0, hits - profile.barrier_hp)
    return max(0, profile.core_hp - core_hits)
