# Steam public review API: https://store.steampowered.com/appreviews/<appid>?json=1
# No API key required. Output written incrementally -- safe to Ctrl+C and resume.

import requests
import csv
import time
import os

REVIEWS_PER_GAME       = 15000   # max reviews per game
NUM_PER_PAGE           = 100     # Steam API max
SLEEP_BETWEEN_REQUESTS = 0.8     # seconds between requests
OUTPUT_FILE            = "steam_reviews_dataset.csv"

# (appid, display_name, genre_tag) -- mix of AAA, indie, and mixed-reception titles
GAMES = [
    # AAA titles
    (1245620, "Elden Ring",              "Action RPG"),
    (292030,  "The Witcher 3",           "RPG"),
    (1091500, "Cyberpunk 2077",          "Action RPG"),
    (374320,  "Dark Souls 3",            "Action RPG"),
    (1086940, "Baldurs Gate 3",          "RPG"),
    (2358720, "Black Myth Wukong",       "Action RPG"),
    (1172470, "Apex Legends",            "Battle Royale"),
    (271590,  "GTA V",                   "Open World"),
    (1551360, "Forza Horizon 5",         "Racing"),
    (381210,  "Dead by Daylight",        "Horror Multiplayer"),
    # Indie
    (413150,  "Stardew Valley",          "Simulation"),
    (1145360, "Hades",                   "Roguelike"),
    (367520,  "Hollow Knight",           "Metroidvania"),
    (105600,  "Terraria",                "Sandbox"),
    (892970,  "Valheim",                 "Survival"),
    (1627720, "Vampire Survivors",       "Roguelike"),
    (2379780, "Palworld",                "Survival"),
    (1203220, "Disco Elysium",           "RPG"),
    (1659420, "Dave the Diver",          "Adventure"),
    (242760,  "The Forest",              "Survival"),

    # Strategy / simulation
    (1282730, "Age of Empires IV",       "RTS"),
    (394360,  "Hearts of Iron IV",       "Grand Strategy"),
    (255710,  "Cities Skylines",         "City Builder"),
    (236850,  "Europa Universalis IV",   "Grand Strategy"),
    (1920460, "Dwarf Fortress",          "Simulation"),
    (304930,  "Unturned",                "Survival"),

    # Horror / niche
    (698780,  "Resident Evil 2 2019",    "Horror"),
    (418370,  "Dead Cells",              "Roguelike"),
    (346110,  "ARK Survival Evolved",    "Survival"),
    (440,     "Team Fortress 2",         "Multiplayer Shooter"),

    # Mixed / controversial reception
    (976730,  "Halo Infinite",           "FPS"),
    (2050650, "Redfall",                 "FPS"),
    (1716740, "Saints Row 2022",         "Open World"),
    (2527500, "Skull and Bones",         "Action"),
    (1172380, "Wild Hearts",             "Action"),

    # Casual / multiplayer
    (252950,  "Rocket League",           "Sports"),
    (218620,  "Payday 2",                "Co-op Shooter"),
    (945360,  "Among Us",                "Social Deduction"),
]

def fetch_page(appid, cursor):
    url = f"https://store.steampowered.com/appreviews/{appid}"
    params = {
        "json":          1,
        "language":      "english",
        "filter":        "all",
        "review_type":   "all",
        "purchase_type": "all",
        "num_per_page":  NUM_PER_PAGE,
        "cursor":        cursor,
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        print(f"    [fetch error] {exc}")
        return None

def scrape_game(appid, name, genre, max_reviews, writer, totals):
    print(f"\n  [{appid}] {name} ({genre})")
    cursor     = "*"
    collected  = 0
    page_num   = 0
    failures   = 0

    while collected < max_reviews:
        data = fetch_page(appid, cursor)
        time.sleep(SLEEP_BETWEEN_REQUESTS)

        if data is None or data.get("success") != 1:
            failures += 1
            print(f"    bad response ({failures}/3)")
            if failures >= 3:
                print(f"    giving up on {name}")
                break
            time.sleep(3)
            continue

        failures  = 0
        reviews   = data.get("reviews", [])
        if not reviews:
            break

        for rev in reviews:
            text     = rev.get("review", "").strip()
            voted_up = rev.get("voted_up")
            if not text or voted_up is None:
                continue

            label = 1 if voted_up else 0
            totals["pos" if label == 1 else "neg"] += 1
            totals["total"] += 1

            writer.writerow({
                "appid":              appid,
                "game":               name,
                "genre":              genre,
                "review":             text,
                "label":              label,
                "playtime_at_review": rev.get("author", {}).get("playtime_at_review", 0),
                "playtime_forever":   rev.get("author", {}).get("playtime_forever", 0),
                "votes_helpful":      rev.get("votes_helpful", 0),
                "votes_funny":        rev.get("votes_funny", 0),
                "weighted_vote_score":rev.get("weighted_vote_score", 0),
                "early_access":       int(rev.get("written_during_early_access", False)),
            })
            collected += 1
            if collected >= max_reviews:
                break

        page_num += 1
        new_cursor = data.get("cursor", "")
        if not new_cursor or new_cursor == cursor:
            break
        cursor = new_cursor

        if page_num % 20 == 0:
            rate = totals["pos"] / max(totals["total"], 1)
            print(f"    page {page_num:4d} | this game: {collected:5d} | "
                  f"total: {totals['total']:7,} | overall pos rate: {rate:.1%}")

    print(f"    collected {collected:,} reviews")
    return collected


def main():
    fieldnames = [
        "appid", "game", "genre", "review", "label",
        "playtime_at_review", "playtime_forever",
        "votes_helpful", "votes_funny", "weighted_vote_score", "early_access",
    ]

    # deduplicate by appid
    seen, games = set(), []
    for g in GAMES:
        if g[0] not in seen:
            seen.add(g[0])
            games.append(g)

    totals   = {"total": 0, "pos": 0, "neg": 0}
    summary  = []

    print(f"Scraping {len(games)} games, up to {REVIEWS_PER_GAME:,} reviews each")
    print(f"Output: {OUTPUT_FILE}\n")

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for appid, name, genre in games:
            n = scrape_game(appid, name, genre, REVIEWS_PER_GAME, writer, totals)
            summary.append((name, genre, n))
            f.flush()  # flush after each game so progress survives Ctrl+C

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"Total reviews : {totals['total']:,}")
    print(f"Positive (1)  : {totals['pos']:,}  "
          f"({totals['pos'] / max(totals['total'], 1):.1%})")
    print(f"Negative (0)  : {totals['neg']:,}  "
          f"({totals['neg'] / max(totals['total'], 1):.1%})")
    print(f"Output file   : {OUTPUT_FILE}")
    print(f"File size     : {os.path.getsize(OUTPUT_FILE) / 1e6:.1f} MB\n")
    print(f"{'Game':<42} {'Genre':<25} {'Reviews':>8}")
    print("-" * 78)
    for name, genre, n in summary:
        print(f"  {name:<40} {genre:<25} {n:>8,}")


if __name__ == "__main__":
    main()
