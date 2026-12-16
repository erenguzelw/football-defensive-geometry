"""Static tactical graphics for the deck (tactical_graphics/). Run from the project root:

    python Final_Video_Presentation/visualization_code/make_graphics.py
"""
from __future__ import annotations

import json
from pathlib import Path

import scenes as SC
import tactical as T

OUT = Path(__file__).resolve().parents[1] / "tactical_graphics"
FULL = {"carrier": 1, "lines": 1, "height": 1, "gap": 1, "lanes": 1, "shift": 1}

# progressive reveal states (slide 2 and the geometry animation)
REVEAL = {
    "1_players": {},
    "2_carrier": {"carrier": 1},
    "3_lines": {"carrier": 1, "lines": 1, "height": 1, "gap": 1},
    "4_lanes": {"carrier": 1, "lines": 1, "height": 1, "gap": 1, "lanes": 1},
    "5_full": FULL,
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = SC.load()
    info = {}
    for key, sc in data["scenes"].items():
        if key == "high":
            for name, layers in REVEAL.items():
                T.pitch_png(sc, OUT / f"high_{name}.png", layers)
        else:
            T.pitch_png(sc, OUT / "low_1_players.png", {})
            T.pitch_png(sc, OUT / "low_5_full.png", FULL)
        T.pitch_png(sc, OUT / f"{key}_6_outcome.png", {}, outcome_frame=sc.frame_end + 10)
        info[key] = {"match_id": sc.match_id, "event_id": sc.event_id, "t0_frame": sc.t0, "pass_frame": sc.frame_end,
                     "clock": sc.clock, "period": sc.period, "score": sc.score, "attempt": sc.attempt,
                     "broken_line": sc.broken_line, "attack": sc.attack_team, "defend": sc.defend_team,
                     "pitch_height_in": T.panel_height(sc.L, sc.W),
                     "line_height": sc.geometry["line_height"], "line_gap": sc.geometry["line_gap"],
                     "open_lanes": len(sc.geometry["open_lanes"]), "shift": sc.geometry["shift"],
                     "duration": sc.duration, "pass_distance": sc.pass_distance}
    nums = SC.headline_numbers(data)
    review = data["review"].head(8).astype(object).where(lambda d: d.notna(), None)
    (OUT.parent / "visualization_code" / "facts.json").write_text(
        json.dumps({"scenes": info, "numbers": nums, "review_top8": review.to_dict("records")}, indent=1, default=float),
        encoding="utf-8")
    print(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
