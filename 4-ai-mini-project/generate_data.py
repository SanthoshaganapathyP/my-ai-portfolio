"""Creates data/player_stats.csv with synthetic (invented) cricket player statistics.

Run:  python generate_data.py
All names and numbers are made up. No real cricketers or real statistics are used.
"""
import os
import random

import pandas as pd

SEED = 42
PLAYERS_PER_TEAM = 9
OUTPUT_PATH = os.path.join("data", "player_stats.csv")

TEAMS = [
    "Northfield Falcons",
    "Riverbend Royals",
    "Coastal Chargers",
    "Highland Strikers",
    "Desert Mavericks",
    "Lakeside Titans",
]

# Invented first names and surnames (not real cricketers).
FIRST_NAMES = [
    "Aarov", "Kellan", "Dovin", "Rishan", "Tavik", "Jorren", "Malek", "Sorin",
    "Nivan", "Eshar", "Corvin", "Zaydan", "Bramel", "Yuvik", "Tobren", "Ishar",
    "Lenox", "Varek", "Omrin", "Pavik", "Quill", "Hadren", "Kiyan", "Welby",
    "Dastan", "Rulen", "Thavin",
]
SURNAMES = [
    "Velmor", "Tarrick", "Quenby", "Halvoran", "Drisco", "Senthur", "Okafreh",
    "Pendrake", "Vashtin", "Lorimar", "Brannock", "Kestrel", "Mavindu",
    "Rathmore", "Solberg", "Tindall", "Ashkar", "Wexley", "Zamora", "Fennick",
    "Garrow", "Ilvane",
]

# Roles in each team of 9: 4 batters, 3 bowlers, 2 all-rounders.
ROLES = ["batter"] * 4 + ["bowler"] * 3 + ["allrounder"] * 2

# Realistic ranges per format:
# (matches, batter runs per match, batter strike rate,
#  bowler wickets per match, bowler economy, part-timer economy)
RANGES = {
    "T20": {"matches": (6, 90), "rpm": (18, 38), "sr": (118, 168),
            "wpm": (0.8, 1.6), "eco": (6.0, 9.4), "part_eco": (8.5, 11.5)},
    "ODI": {"matches": (6, 150), "rpm": (26, 48), "sr": (76, 106),
            "wpm": (1.0, 1.9), "eco": (4.2, 6.2), "part_eco": (5.8, 7.5)},
    "Test": {"matches": (6, 100), "rpm": (45, 85), "sr": (40, 66),
             "wpm": (2.4, 4.4), "eco": (2.4, 3.6), "part_eco": (3.4, 4.6)},
}
FORMATS = list(RANGES.keys())


def make_names(rng, count):
    """Return `count` unique invented player names."""
    names = set()
    while len(names) < count:
        names.add(f"{rng.choice(FIRST_NAMES)} {rng.choice(SURNAMES)}")
    return sorted(names)


def make_row(rng, player, team, fmt, role, matches=None):
    """Build one row (one player in one format)."""
    r = RANGES[fmt]
    if matches is None:
        matches = rng.randint(*r["matches"])

    if role == "batter":
        rpm = rng.uniform(*r["rpm"])
        sr = rng.uniform(*r["sr"])
        wpm = 0.0  # batters take no wickets in this dataset
        eco = rng.uniform(*r["part_eco"])
    elif role == "bowler":
        rpm = rng.uniform(r["rpm"][0] * 0.15, r["rpm"][0] * 0.5)
        sr = rng.uniform(r["sr"][0] * 0.7, r["sr"][0] * 0.95)
        wpm = rng.uniform(*r["wpm"])
        eco = rng.uniform(*r["eco"])
    else:  # all-rounder
        rpm = rng.uniform(r["rpm"][0] * 0.7, r["rpm"][1] * 0.75)
        sr = rng.uniform(r["sr"][0] * 0.95, r["sr"][1] * 0.97)
        wpm = rng.uniform(r["wpm"][0] * 0.6, r["wpm"][1] * 0.8)
        eco = rng.uniform(r["eco"][0] * 1.03, r["eco"][1] * 1.08)

    wickets = int(round(wpm * matches))
    if role != "batter" and matches > 0:
        wickets = max(wickets, 1)

    return {
        "player": player,
        "team": team,
        "format": fmt,
        "matches": matches,
        "runs": int(round(rpm * matches)),
        "strike_rate": round(sr, 2) if matches > 0 else 0.0,
        "wickets": wickets,
        "economy": round(eco, 2) if matches > 0 else 0.0,
    }


def main():
    rng = random.Random(SEED)
    names = make_names(rng, len(TEAMS) * PLAYERS_PER_TEAM)
    rng.shuffle(names)

    rows = []
    index = 0
    for team in TEAMS:
        for role in ROLES:
            player = names[index]
            # Most players play two or three formats; every 9th plays only one.
            if index % 9 == 4:
                formats = [rng.choice(FORMATS)]
            elif index % 3 == 0:
                formats = rng.sample(FORMATS, 2)
            else:
                formats = list(FORMATS)
            for fmt in FORMATS:  # keep T20, ODI, Test order
                if fmt in formats:
                    rows.append(make_row(rng, player, team, fmt, role))
            index += 1

    # Edge-case rows: players below the 5-match minimum and one with 0 matches.
    rows.append(make_row(rng, "Odrin Calloway", TEAMS[0], "T20", "batter", matches=3))
    rows.append(make_row(rng, "Merrik Stanlow", TEAMS[2], "ODI", "bowler", matches=2))
    rows.append(make_row(rng, "Pell Harrowick", TEAMS[4], "T20", "allrounder", matches=0))

    df = pd.DataFrame(rows)
    assert len(df) >= 120, "Need at least 120 rows"

    os.makedirs("data", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df)} rows, {df['player'].nunique()} players, "
          f"{df['team'].nunique()} teams to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
