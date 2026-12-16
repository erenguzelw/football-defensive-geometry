# Analysis plan, written before the held-out matches were opened

*English translation of the Turkish original. Content unchanged.*

Honesty note: the variables below were chosen after an exploratory screening on the 15 development matches (144
candidates) and expert discussion. Out-of-fold scores on the development matches are therefore OPTIMISTIC. The only
independent evidence is the 5 locked matches (and even those are not independent for the six geometry variables of the
first version, M1; they are clean only for the gain of this second version).

## Variables (10)

- Defensive shape (M2): `def_centroid_shift_1s`, `centroid_signed_dy`, `l0_gap_at_ball`
- Passing lanes, defence-attack interaction (M3): `att_best_margin_beyond_l1`, `n_open_lanes_beyond_l1`,
  `pc_att_share_between_lines`
- Attacking positions and movement (M4): `carrier_vel_goal_05`, `att_def_centroid_dx`, `n_att_between_lines`,
  `n_runner_zone`
- Pure attack family (uses no defender positions; only for the CA test): `carrier_vel_goal_05`, `att_mean_vel_goal`,
  `att_n_ahead_ball`, `att_width`, `att_centroid_ball_dx`
- Excluded: `lastline_acc` (may be a reaction to the incoming ball; sensitivity only), `overload_ballside_ahead`
  (suppression effect), `hull_area` (redundant)

## Models

M0 context; M1 = M0 + 6 first-version geometry variables; M2; M3 = M2 + lanes; M4 = M3 + attack;
M5 = M4 + splines (`nearest_def_dist`, `n_behind_ball`, `last_line_max_gap_y`); M6 = LightGBM (M4 variables, small
nested grid); CA = M0 + pure attack; CAG = CA + 6 first-version geometry + 3 defensive shape.

## Primary hypotheses (locked test: train on the 15 development matches, predict the 5 matches once)

- H1: CAG beats CA (difference in AUC > 0 and in log loss < 0): defensive shape carries information even when the attack
  is known.
- H2: M5 beats M1 (difference in AUC > 0 and in log loss < 0): the gain of the second version generalises.

Primary metrics: log loss and ROC-AUC. Holm correction over H1 and H2. Everything else is secondary or exploratory.
Power warning: with 5 matches, AUC differences smaller than about 0.015-0.04 may not be detectable.
Decision rule: on the development matches, an AUC difference below 0.002 counts as noise. No model is changed after the
locked test is opened.
