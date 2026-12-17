# Reading the block: defensive shape and line-break attempts

**Video (2:41):** [Measuring Defensive Shape at Ball Reception](https://youtu.be/17ZctOTw1rw)

## The question

A pass that breaks the last lines of an organised block can change a match, and an analyst cannot review every
possession. **Does the shape of the defence, at the moment an attacker receives the ball, signal that a line-break
attempt is coming?**

## Data

SkillCorner open data for Analytics Cup 2.0: Australian A-League 2024/25, tracking and dynamic events for 20 matches
(10 of them added for this edition), downloaded at a fixed commit. The sample is every possession against a high, medium
or low block that ends in a pass and has a line-break label, which SkillCorner defines against an organised defence:
8,597 possessions, of which 1,242 (14%) attempt to break the second-last or last line. An attempt counts whether or not
it succeeds.

Positions, velocities and lines come from tracking frames at or before the reception. Two SkillCorner labels, pressure
and block type, may use slightly later information. In a post-hoc check, refitting without both changes little on the
held-out matches (AUC 0.681 against 0.683).

## Method

The main model, **M5**, is a ridge logistic regression on 20 variables:

- **context:** ball position, pressure, block type;
- **line geometry:** last-line height, gap between lines, largest gap in the last line, distance to the nearest
  defender, defenders behind the ball, block width;
- **defensive shape:** movement of the block in the last second, how far it has shifted towards the ball, the gap in
  front of the ball;
- **passing lanes and attack:** open lanes, space control, runners and the speed of the receiver.

It stays readable: the effect of every variable can be plotted. Five matches were set aside at random before the new
variables were computed; variables were screened on the other 15.

![Two held-out possessions](figures/readme_fig_examples.png)

*Same match, almost the same block height. Left: a stretched block with five open lanes behind the second line; score 71
out of 100, and the pass is attempted. Right: a tight block with no open lane; score 3, no attempt. Chosen by a fixed rule
from held-out matches with usable tracking. Scores rank moments; they are not calibrated probabilities.*

## Results

| Five held-out matches | AUC | Log loss | Lift of the top 10% |
|---|---|---|---|
| M1: context + line geometry | 0.623 | 0.416 | 1.53 |
| **M5: main model** | **0.683** | **0.402** | **1.95** |

*(Lower log loss is better. Lift: how many times more attempts the review list holds than the same number of possessions
picked at random. The list is the top 10% of each defending team in each match.)*

**What an analyst gets.** Review that list and about **30 in 100** of its moments are line-break attempts, against **15 in
100** at random: 56 of 189 on five matches the model never trained on (lift 1.95, 95% match-bootstrap interval 1.33 to
2.57; better than random in four of five matches). Ranking all matches together instead gives 2.01.

M5 improves on M1 in all five held-out matches (AUC +0.061, interval 0.042 to 0.081).

**The defence adds information of its own.** Adding line geometry and defensive shape to a model that already knows the
ball and the attackers raises AUC by 0.047 (interval 0.032 to 0.065), a comparison fixed before the test. It does not
clearly change the lift of the top 10%: the gain in the shortlist comes from the whole model.

A more flexible model (LightGBM) reaches slightly more: AUC 0.703 against 0.683 on held-out matches, 0.719 against 0.716
over all matches. We keep the readable one. The notebook also compares equal review budgets (5%, 10%, 20%) under three
ways of building the list, and shows calibration and the direction and contribution of the variables.

## How to use it

M5 builds a **post-match video review list** of the moments where the situation invited a line-breaking pass. It does not
say that the pass will happen or succeed, and its relationships are not causal.

## Limitations and next step

- One league and 20 matches; five held-out matches give few independent units.
- Only possessions that end in a pass are scored (about 90% of possessions against a block), so this is not a live alarm.
- Scores are too extreme on the held-out matches (calibration slope 0.75). An elastic net or recalibration did not
  repair this.
- Players outside the camera view have estimated positions, and the tracking is processed after the match.

Next, a hazard model could follow the possession frame by frame and ask when the pass will be attempted.

## Run it

Python 3.12. The notebook downloads the data (about 1.8 GB) from
[SkillCorner/opendata](https://github.com/SkillCorner/opendata); nothing else is needed.

```bash
git clone https://github.com/erenguzelw/football-defensive-geometry.git
cd football-defensive-geometry
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace submission.ipynb
```

You can also open `submission.ipynb` in VS Code or Jupyter and run all cells. If you already have a clone of the data,
set `SKILLCORNER_DATA_DIR` to its `data/` folder.

The code is in `src/acup/`: data download and loading, line detection, features, models and evaluation, and the pitch
figure. Unit tests need no data
(`pip install pytest`, then `python -m pytest -q`).

## Licence

Built with NumPy, pandas, SciPy, scikit-learn, LightGBM, PyArrow, matplotlib and mplsoccer.
The analysis plan written before the held-out matches were opened is in `docs/preregistration.md` (translated from
Turkish).

MIT, see `LICENSE.md`. The SkillCorner data are not included and keep their own terms.
