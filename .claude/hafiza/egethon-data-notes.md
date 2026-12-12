---
name: egethon-data-notes
description: Non-obvious facts about the EGETHON AIS dataset (track_id continuity, gate latitudes, missing fields)
metadata:
  type: project
---
- track_id is stable across daily files: 180 of 182 pairs near midnight were continuous, so tracks can be concatenated across days.
- Along the Istanbul Strait, latitude rises monotonically on the shipping route, so it works as a progress coordinate. Gates used: south at lat 41.005 (lon 28.975–29.02), north at lat 41.21 (lon 29.09–29.17).
- About 58% of headings are 511 (missing) and about 61% of ROT values are -128 overall, mostly Class B vessels. Large Class A tankers have heading about 96% of the time.
- Result as of 2026-12-11: 453 S→N tanker transits, 381 of them "usable"; median transit about 96 minutes, median speed about 9 knots.

Related: [[egethon-hackathon]]
- Insights from step 0.5 data analysis (2026-12-11): large ships transit in one-way blocks (VTS), so oncoming large ships are rare (about 4% of samples). Real captains barely change speed for a slower vessel ahead (±0.2 kn); instead they overtake by moving 50–80 m to port when the vessel is directly ahead (lateral gap under 100 m). Real tankers' closest approach to other large ships is median 340 m hull-to-hull.
