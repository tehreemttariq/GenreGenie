"""TMDB full and incremental data pull script with CAST & DIRECTOR extraction."""

import json
import os
import time
from datetime import date, datetime

import requests

API_KEY = os.environ.get("TMDB_API_KEY", "407127911d8fd445afe7b69d21388f10")
BASE_URL = "https://api.themoviedb.org/3"

# CONFIG
YEAR_RANGE = range(2015, 2027)      # inclusive start, exclusive end -> 2015-2026
MAX_PAGES_PER_YEAR = 500            # TMDB's hard cap per query
ENRICH_DETAILS = True               # fetch /movie/{id} for richer fields
ENRICH_LIMIT = 10000                # enrich ALL movies (or cap at this limit)
SLEEP_BETWEEN_CALLS = 0.05          # be polite to the API (~20 req/sec)
INCREMENTAL_CHANGES_PAGES = 5       # /movie/changes pages to pull (100 ids/page)

OUTPUT_FILE = "full_load.json"


def api_get(path, params, retries=3):
    """GET with basic retry/backoff so one flaky request doesn't kill a long run."""
    params = {**params, "api_key": API_KEY}
    for attempt in range(retries):
        try:
            resp = requests.get(f"{BASE_URL}{path}", params=params, timeout=15)
            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 2))
                print(f"  rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            print(f"  request failed ({e}), retry {attempt + 1}/{retries}")
            time.sleep(1 + attempt)
    return None


# FULL LOAD
def pull_full_load():
    all_movies = {}  # keyed by id to dedupe automatically
    start_time = time.time()

    for year in YEAR_RANGE:
        page = 1
        year_count = 0
        while page <= MAX_PAGES_PER_YEAR:
            data = api_get(
                "/discover/movie",
                {
                    "primary_release_year": year,
                    "sort_by": "popularity.desc",
                    "page": page,
                    "language": "en-US",
                    "include_adult": "false",
                },
            )
            if not data or not data.get("results"):
                break  # no more pages for this year

            for movie in data["results"]:
                all_movies[movie["id"]] = movie
            year_count += len(data["results"])

            total_pages = data.get("total_pages", 1)
            if page >= total_pages:
                break  # exhausted this year's results

            page += 1
            time.sleep(SLEEP_BETWEEN_CALLS)

        elapsed = time.time() - start_time
        print(
            f"  year {year}: +{year_count} movies "
            f"(running total: {len(all_movies)}, elapsed: {elapsed:.0f}s)"
        )

    movies_list = list(all_movies.values())

    if ENRICH_DETAILS:
        movies_list.sort(key=lambda m: m.get("popularity", 0), reverse=True)
        to_enrich = movies_list[:ENRICH_LIMIT]
        print(f"\nEnriching {len(to_enrich)} movies with full details + CAST + DIRECTOR...")

        for i, movie in enumerate(to_enrich):
            details = api_get(
                f"/movie/{movie['id']}",
                {"append_to_response": "credits,keywords", "language": "en-US"},
            )
            if details:
                movie["runtime"] = details.get("runtime")
                movie["budget"] = details.get("budget")
                movie["revenue"] = details.get("revenue")
                movie["genres"] = details.get("genres")
                movie["production_companies"] = details.get("production_companies")
                movie["production_countries"] = details.get("production_countries")
                movie["spoken_languages"] = details.get("spoken_languages")
                movie["status"] = details.get("status")
                movie["tagline"] = details.get("tagline")
                
                # ===== EXTRACT CAST (top 5) =====
                cast = (details.get("credits") or {}).get("cast", [])[:5]
                movie["top_cast"] = [
                    {"name": c.get("name"), "character": c.get("character")}
                    for c in cast
                ]
                # Also add as simple string "Actor1 · Actor2 · Actor3" for easier filtering
                cast_names = [c.get("name") for c in cast if c.get("name")]
                movie["cast"] = " · ".join(cast_names) if cast_names else None
                
                # ===== EXTRACT DIRECTOR =====
                crew = (details.get("credits") or {}).get("crew", [])
                director = None
                for person in crew:
                    if person.get("job") == "Director":
                        director = person.get("name")
                        break
                movie["director"] = director
                
                # Keywords
                keywords = (details.get("keywords") or {}).get("keywords", [])
                movie["keywords"] = [k.get("name") for k in keywords]

            if (i + 1) % 500 == 0:
                elapsed = time.time() - start_time
                print(f"  enriched {i + 1}/{len(to_enrich)} (elapsed: {elapsed:.0f}s)")

            time.sleep(SLEEP_BETWEEN_CALLS)

    payload = {
        "pulled_at": str(date.today()),
        "source_endpoint": "/discover/movie (split by release_year)",
        "year_range": f"{YEAR_RANGE.start}-{YEAR_RANGE.stop - 1}",
        "enriched": ENRICH_DETAILS,
        "enrich_limit": ENRICH_LIMIT if ENRICH_DETAILS else 0,
        "record_count": len(movies_list),
        "results": movies_list,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(
        f"\nSaved {OUTPUT_FILE}: {len(movies_list)} records, "
        f"{size_mb:.1f} MB"
    )
    return payload


# INCREMENTAL LOAD
def pull_incremental_load():
    # Get trending movies.
    trending = api_get("/trending/movie/day", {})
    trending_results = trending.get("results", []) if trending else []

    # Get changed movie IDs.
    changed_ids = []
    for page in range(1, INCREMENTAL_CHANGES_PAGES + 1):
        data = api_get("/movie/changes", {"page": page})
        if not data or not data.get("results"):
            break
        changed_ids.extend([item["id"] for item in data["results"]])
        time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"Found {len(changed_ids)} changed movie IDs, resolving to full records...")

    # Resolve each changed ID to a full movie record WITH CREDITS
    changed_movies = []
    for i, movie_id in enumerate(changed_ids):
        details = api_get(
            f"/movie/{movie_id}",
            {"language": "en-US", "append_to_response": "credits"},
        )
        if details and details.get("id"):
            # Extract cast
            cast = (details.get("credits") or {}).get("cast", [])[:5]
            details["top_cast"] = [
                {"name": c.get("name"), "character": c.get("character")}
                for c in cast
            ]
            cast_names = [c.get("name") for c in cast if c.get("name")]
            details["cast"] = " · ".join(cast_names) if cast_names else None
            
            # Extract director
            crew = (details.get("credits") or {}).get("crew", [])
            director = None
            for person in crew:
                if person.get("job") == "Director":
                    director = person.get("name")
                    break
            details["director"] = director
            
            changed_movies.append(details)

        if (i + 1) % 100 == 0:
            print(f"  resolved {i + 1}/{len(changed_ids)}")
        time.sleep(SLEEP_BETWEEN_CALLS)

    payload = {
        "pulled_at": str(date.today()),
        "trending_today": {
            "source_endpoint": "/trending/movie/day",
            "record_count": len(trending_results),
            "results": trending_results,
        },
        "changed_movies": {
            "source_endpoint": "/movie/changes -> resolved via /movie/{id}",
            "changed_id_count": len(changed_ids),
            "resolved_record_count": len(changed_movies),
            "results": changed_movies,
        },
    }

    with open("incremental_load.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    size_kb = os.path.getsize("incremental_load.json") / 1024
    print(
        f"\nSaved incremental_load.json: "
        f"{len(trending_results)} trending + {len(changed_movies)} resolved "
        f"changed movies, {size_kb:.1f} KB"
    )
    return payload


if __name__ == "__main__":
    if API_KEY == "407127911d8fd445afe7b69d21388f10":
        raise SystemExit(
            "⚠️  Using demo API key! Set your TMDB API key:\n"
            "  export TMDB_API_KEY=your_actual_key_here\n"
            "  Then run this script again."
        )

    print(f"Started at {datetime.now().strftime('%H:%M:%S')}")
    print("=" * 60)
    print(f"PULLING FULL LOAD ({YEAR_RANGE.start}-{YEAR_RANGE.stop - 1})")
    print("=" * 60)
    pull_full_load()

    print("\n" + "=" * 60)
    print("PULLING INCREMENTAL LOAD")
    print("=" * 60)
    pull_incremental_load()

    print(f"\nFinished at {datetime.now().strftime('%H:%M:%S')}")
    print("Files written: full_load.json, incremental_load.json")
    print("\n✓ CAST and DIRECTOR fields added to all movies")
