// Builds Analytics_Cup_2_Final.pptx from the tactical graphics and facts.json.
// Run:  NODE_PATH=<folder with pptxgenjs> node build_deck.js
// Every number on a slide is read from facts.json (written by make_graphics.py) or quoted in a comment with its source.
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const G = (f) => path.join(ROOT, "tactical_graphics", f);
const facts = JSON.parse(fs.readFileSync(path.join(__dirname, "facts.json"), "utf8"));
const N = facts.numbers, HI = facts.scenes.high, LO = facts.scenes.low;
const NARR = JSON.parse(fs.readFileSync(path.join(__dirname, "narration.json"), "utf8"));
let NOTE = 0;
const APPLY_THEME = process.env.APPLY_THEME;  // path to the pptx skill's apply_theme.js (optional)

const THEME = {
  name: "Before the Pass",
  headFontFace: "Bahnschrift SemiBold",
  bodyFontFace: "Bahnschrift",
  // dark deck: text1/background1 are mapped so that default text is light on the dark background
  colors: {
    dk1: "F4F7FA", lt1: "07111F", dk2: "A4B4C8", lt2: "101E30",
    accent1: "45C6FF", accent2: "FF755E", accent3: "4ADE80", accent4: "FBBF24", accent5: "B69CFF", accent6: "5D6F86",
    hlink: "45C6FF", folHlink: "B69CFF",
  },
};
const HEX = { bg: "07111F", bg2: "101E30", text: "F4F7FA", text2: "A4B4C8", muted: "5D6F86", def: "45C6FF",
  att: "FF755E", lane: "4ADE80", geom: "FBBF24", move: "B69CFF", line: "26384F" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Before the Pass";
pres.author = "Analytics Cup 2.0 entry";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const TEXT = C.text1, TEXT2 = C.text2, BG = C.background1, BG2 = C.background2;
const DEF = C.accent1, ATT = C.accent2, LANE = C.accent3, GEOM = C.accent4, MOVE = C.accent5, MUTED = C.accent6;

// pitch panel: same geometry as tactical.PANEL (x=4.35, y=0.95, w=8.55 in)
const PANEL = { x: 4.35, y: 0.7, w: 8.55 };
const LEFT = { x: 0.55, w: 3.5 };

pres.defineSlideMaster({
  title: "PITCH", background: { color: HEX.bg },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: LEFT.x, y: 0.55, w: LEFT.w, h: 0.35, fontSize: 13,
      color: C.text2, charSpacing: 2, margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: LEFT.x, y: 0.95, w: LEFT.w, h: 1.55, fontSize: 30,
      color: C.text1, margin: 0, valign: "top", fontFace: THEME.headFontFace, lineSpacingMultiple: 0.95, align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "FULL", background: { color: HEX.bg },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.55, y: 0.55, w: 12.2, h: 0.35, fontSize: 13,
      color: C.text2, charSpacing: 2, margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.55, y: 0.95, w: 12.2, h: 0.85, fontSize: 34,
      color: C.text1, margin: 0, valign: "top", fontFace: THEME.headFontFace, align: "left" }, text: "" } },
  ],
});

const tb = (slide, text, o) => slide.addText(text, { isTextBox: true, margin: 0, color: TEXT, fontSize: 16, valign: "top", ...o });
const pitch = (slide, file, h, name) => slide.addImage({ path: G(file), x: PANEL.x, y: PANEL.y, w: PANEL.w, h, objectName: name,
  altText: "Pitch from real SkillCorner tracking at the reception frame. Blue: defending team, orange: attacking team." });
const pct = (v) => `${(100 * v).toFixed(1)}%`;
const r0 = (v) => Math.round(v);
let sec = null;
const slideOf = (master, section, kicker, title) => {
  if (section !== sec) { pres.addSection({ title: section }); sec = section; }
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(kicker.toUpperCase(), { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  return s;
};
const legend = (slide, y) => {  // compact legend under the left column
  const items = [["def", DEF, "Defending team"], ["att", ATT, "Attacking team"]];
  items.forEach(([k, col, lab], i) => {
    slide.addShape(pres.shapes.OVAL, { x: LEFT.x, y: y + i * 0.3 + 0.05, w: 0.16, h: 0.16, fill: { color: col }, line: { color: col, width: 0 }, objectName: `legend-${k}` });
    tb(slide, lab, { x: LEFT.x + 0.28, y: y + i * 0.3, w: 3.0, h: 0.26, fontSize: 14, color: TEXT2 });
  });
  slide.addShape(pres.shapes.OVAL, { x: LEFT.x, y: y + 0.65, w: 0.16, h: 0.16, fill: { color: HEX.bg }, line: { color: HEX.text2, width: 1.5 }, objectName: "legend-hollow" });
  tb(slide, "Hollow: position estimated by SkillCorner", { x: LEFT.x + 0.28, y: y + 0.6, w: 3.3, h: 0.26, fontSize: 14, color: TEXT2 });
};

// ---------------------------------------------------------------- 1 hook
{
  const s = slideOf("PITCH", "Question", "Analytics Cup 2.0", "Before the pass");
  pitch(s, "high_1_players.png", HI.pitch_height_in, "pitch-freeze-frame");
  tb(s, "The ball arrives. Will the next pass try to break the line?", { x: LEFT.x, y: 1.75, w: LEFT.w, h: 1.6, fontSize: 24, color: TEXT, fontFace: THEME.headFontFace });
  tb(s, `Freeze frame: ${HI.attack} have just received the ball against ${HI.defend}. A-League 2024/25, minute ${HI.clock.split(":")[0]}.`,
    { x: LEFT.x, y: 3.75, w: LEFT.w, h: 1.0, fontSize: 15, color: TEXT2 });
  legend(s, 5.55);
  s.addNotes(NARR[NOTE++].en);
}

// ---------------------------------------------------------------- 2 the moment
{
  const s = slideOf("PITCH", "Question", "The moment", "Read the block when the ball arrives");
  pitch(s, "high_4_lanes.png", HI.pitch_height_in, "pitch-reading-the-block");
  const rows = [
    ["ring", TEXT, "Ball just received"],
    ["line", DEF, "Solid: last line.  Dashed: second line"],
    ["span", GEOM, `${r0(HI.line_height)} m from goal,  ${r0(HI.line_gap)} m between lines`],
    ["lane", LANE, `${HI.open_lanes} open lanes behind the second line`],
  ];
  rows.forEach(([k, col, lab], i) => {
    const y = 2.75 + i * 0.62;
    if (k === "ring") s.addShape(pres.shapes.OVAL, { x: LEFT.x, y: y + 0.03, w: 0.26, h: 0.26, fill: { color: HEX.bg }, line: { color: HEX.text, width: 2 }, objectName: "key-ring" });
    else s.addShape(pres.shapes.LINE, { x: LEFT.x, y: y + 0.16, w: 0.3, h: 0, line: { color: col, width: 3, dashType: k === "line" ? "solid" : "solid" }, objectName: `key-${k}` });
    tb(s, lab, { x: LEFT.x + 0.5, y, w: 3.0, h: 0.55, fontSize: 16, color: TEXT });
  });
  tb(s, "All of this is read from tracking at this frame and the second before it.", { x: LEFT.x, y: 5.6, w: LEFT.w, h: 0.8, fontSize: 15, color: TEXT2 });
  s.addNotes(NARR[NOTE++].en);
}

// ---------------------------------------------------------------- 3 the analyst's problem
{
  const s = slideOf("FULL", "Question", "The analyst's problem", "Too many moments, about a second each");
  const stats = [
    [`≈${r0(N.possessions_per_match)}`, "passes per match against\nan organised defence", TEXT],
    [`${N.median_duration.toFixed(1)} s`, "median time between receiving\nthe ball and passing it", TEXT],
    ["1 in 7", "of these passes tries to break\nthe last or second-last line", GEOM],
  ];
  stats.forEach(([big, lab, col], i) => {
    const x = 0.55 + i * 4.2;
    tb(s, big, { x, y: 2.35, w: 3.9, h: 1.3, fontSize: 72, color: col, fontFace: THEME.headFontFace });
    tb(s, lab, { x, y: 3.75, w: 3.9, h: 0.9, fontSize: 17, color: TEXT2 });
  });
  // a line of 43 dots: one dot = 10 moments; the gold ones are the attempts (1 in 7)
  const n = 43, gold = Math.round(n * N.n_attempts / N.n_possessions);
  for (let i = 0; i < n; i++) {
    const isA = i % 7 === 3 && i / 7 < gold;
    s.addShape(pres.shapes.OVAL, { x: 0.55 + i * 0.285, y: 5.5, w: 0.17, h: 0.17,
      fill: { color: isA ? HEX.geom : HEX.line }, line: { color: isA ? HEX.geom : HEX.line, width: 0 }, objectName: `dot-${i}` });
  }
  tb(s, `One average match, one dot = 10 passes. Share of attempts: ${pct(N.n_attempts / N.n_possessions)} over all ${N.n_matches} matches.`,
    { x: 0.55, y: 5.9, w: 12.2, h: 0.4, fontSize: 14, color: TEXT2 });
  s.addNotes(NARR[NOTE++].en);
}

// ---------------------------------------------------------------- 4 pipeline
{
  const s = slideOf("FULL", "Method", "How it works", "From one reception to a review list");
  const steps = [
    ["Tracking", "SkillCorner, 10 frames\nper second"],
    ["Reception", "the frame the ball\narrives, and 1 s before"],
    ["Measure", "the block, the lanes\nand the attackers"],
    ["Score", "a simple logistic\nmodel, 20 inputs"],
    ["Rank", "each team's moments\nin each match"],
  ];
  const y = 2.45, x0 = 1.05, dx = 2.75;
  s.addShape(pres.shapes.LINE, { x: x0 + 0.3, y: y + 0.3, w: dx * 4, h: 0, line: { color: HEX.line, width: 2 }, objectName: "flow-line" });
  steps.forEach(([h, sub], i) => {
    const x = x0 + i * dx;
    const hot = i === 1;
    s.addShape(pres.shapes.OVAL, { x, y, w: 0.6, h: 0.6, fill: { color: hot ? HEX.geom : HEX.bg2 }, line: { color: hot ? HEX.geom : HEX.def, width: 2 }, objectName: `step-${i + 1}` });
    tb(s, String(i + 1), { x, y, w: 0.6, h: 0.6, fontSize: 18, align: "center", valign: "middle", color: hot ? BG : TEXT, fontFace: THEME.headFontFace });
    tb(s, h, { x: x - 0.7, y: y + 0.8, w: 2.0, h: 0.4, fontSize: 20, align: "center", fontFace: THEME.headFontFace });
    tb(s, sub, { x: x - 0.8, y: y + 1.25, w: 2.2, h: 0.75, fontSize: 14, align: "center", color: TEXT2 });
  });
  // what the model sees / what it predicts
  tb(s, [
    { text: "Input  ", options: { color: GEOM, fontFace: THEME.headFontFace } },
    { text: "tracking up to the reception. Two SkillCorner labels (pressure, block type) may use slightly later information; without them the results barely change." },
  ], { x: 0.55, y: 4.65, w: 6.0, h: 1.1, fontSize: 17 });
  tb(s, [
    { text: "Target  ", options: { color: GEOM, fontFace: THEME.headFontFace } },
    { text: "does the next pass try to break the last or second-last line? An attempt counts, successful or not." },
  ], { x: 6.85, y: 4.65, w: 5.9, h: 1.1, fontSize: 17 });
  tb(s, `Trained on ${N.n_matches - N.n_held_matches} matches, tested on ${N.n_held_matches} others (${N.n_held.toLocaleString("en-US")} of ${N.n_possessions.toLocaleString("en-US")} moments).`,
    { x: 0.55, y: 6.05, w: 12.2, h: 0.35, fontSize: 15, color: TEXT2 });
  tb(s, "Only receptions that ended in a pass are scored: a post-match review tool, not a live alarm.",
    { x: 0.55, y: 6.45, w: 12.2, h: 0.35, fontSize: 15, color: TEXT2 });
  s.addNotes(NARR[NOTE++].en);
}

// ---------------------------------------------------------------- 5 high example
const scoreBlock = (s, sc, outcome, y0) => {
  tb(s, "MODEL SCORE", { x: LEFT.x, y: y0, w: LEFT.w, h: 0.3, fontSize: 13, color: TEXT2, charSpacing: 2 });
  tb(s, String(r0(100 * sc.score)), { x: LEFT.x, y: y0 + 0.3, w: LEFT.w, h: 1.2, fontSize: 80, color: GEOM, fontFace: THEME.headFontFace });
  tb(s, "out of 100: a ranking score, not a calibrated probability.", { x: LEFT.x, y: y0 + 1.55, w: LEFT.w, h: 0.55, fontSize: 14, color: TEXT2 });
  tb(s, "WHAT HAPPENED NEXT", { x: LEFT.x, y: y0 + 2.35, w: LEFT.w, h: 0.3, fontSize: 13, color: TEXT2, charSpacing: 2 });
  tb(s, outcome, { x: LEFT.x, y: y0 + 2.7, w: LEFT.w, h: 0.9, fontSize: 17 });
};
{
  const s = slideOf("PITCH", "Examples", "Example 1  ·  test match", "High and stretched");
  pitch(s, "high_5_full.png", HI.pitch_height_in, "pitch-high-score");
  scoreBlock(s, HI, `${HI.duration.toFixed(1)} s later, the pass broke the second-last line.`, 2.25);
  tb(s, "Purple arrow: how the block moved in the last second.", { x: LEFT.x, y: 6.15, w: LEFT.w, h: 0.5, fontSize: 14, color: MOVE });
  s.addNotes(NARR[NOTE++].en);
}

// ---------------------------------------------------------------- 6 low example
{
  const s = slideOf("PITCH", "Examples", "Example 2  ·  same match", "As high, but tight");
  pitch(s, "low_5_full.png", LO.pitch_height_in, "pitch-low-score");
  scoreBlock(s, LO, "No attempt. The pass went sideways, in front of the block.", 2.25);
  tb(s, `${Math.round(LO.line_gap)} m between the lines, ${LO.open_lanes} open lanes. Example 1: ${Math.round(HI.line_gap)} m and ${HI.open_lanes}.`, { x: LEFT.x, y: 6.15, w: LEFT.w, h: 0.55, fontSize: 14, color: TEXT2 });
  tb(s, "Fixed rule on the 5 test matches: highest-scored attempt; lowest-scored non-attempt within 10 m along the pitch. Both need half the block on camera and a consistent ball track.",
    { x: PANEL.x, y: 6.9, w: PANEL.w, h: 0.45, fontSize: 12, color: TEXT2 });
  s.addNotes(NARR[NOTE++].en);
}

// ---------------------------------------------------------------- 7 result
{
  const s = slideOf("FULL", "Result", "Result on 5 unseen matches", "Same review time, about twice the attempts");
  const grid = (x, y, filled, color, name) => {
    for (let i = 0; i < N.top10_reviewed; i++) {
      const c = i % 19, r = Math.floor(i / 19), on = i < filled;
      s.addShape(pres.shapes.RECTANGLE, { x: x + c * 0.2, y: y + r * 0.2, w: 0.15, h: 0.15,
        fill: { color: on ? color : HEX.line }, line: { color: on ? color : HEX.line, width: 0 }, objectName: `${name}-${i}` });
    }
  };
  const hits = r0(N.top10_hits), rnd = r0(N.random_hits);
  tb(s, "Top 10% per team and match", { x: 0.55, y: 2.15, w: 3.9, h: 0.4, fontSize: 18, fontFace: THEME.headFontFace });
  grid(0.55, 2.7, hits, HEX.geom, "model");
  tb(s, [{ text: `${hits}`, options: { color: GEOM, fontFace: THEME.headFontFace, fontSize: 28 } },
    { text: `  attempts  (${pct(N.top10_precision)})`, options: { fontSize: 16 } }],
    { x: 0.55, y: 4.85, w: 4.2, h: 0.55, valign: "bottom" });
  tb(s, `${N.top10_reviewed} picked at random`, { x: 4.95, y: 2.15, w: 3.9, h: 0.4, fontSize: 18, fontFace: THEME.headFontFace });
  grid(4.95, 2.7, rnd, HEX.text2, "random");
  tb(s, [{ text: `${rnd}`, options: { color: TEXT2, fontFace: THEME.headFontFace, fontSize: 28 } },
    { text: `  attempts expected  (${pct(N.base_rate)})`, options: { fontSize: 16, color: TEXT2 } }],
    { x: 4.95, y: 4.85, w: 4.2, h: 0.55, valign: "bottom" });
  tb(s, `${N.lift.toFixed(2)}×`, { x: 9.55, y: 2.45, w: 3.3, h: 1.3, fontSize: 80, color: GEOM, fontFace: THEME.headFontFace });
  tb(s, `more attempts than random\n95% interval ${N.lift_ci[0].toFixed(1)}–${N.lift_ci[1].toFixed(1)}×, resampling matches\nBetter than random in ${N.matches_above_random} of ${N.n_held_matches} test matches`,
    { x: 9.55, y: 3.85, w: 3.3, h: 1.5, fontSize: 15, color: TEXT2, paraSpaceAfter: 4 });
  tb(s, `5 test matches, never used for training: ${N.n_held.toLocaleString("en-US")} moments, ${N.n_held_attempts} attempts. One square = one moment.`,
    { x: 0.55, y: 5.75, w: 12.2, h: 0.35, fontSize: 14, color: TEXT2 });
  tb(s, [
    { text: "Defence matters  ", options: { color: DEF, fontFace: THEME.headFontFace } },
    { text: `adding its geometry to ball and attacker positions raises AUC by ${N.shape_auc_gain[0].toFixed(3)} (95% ${N.shape_auc_gain[1].toFixed(3)}–${N.shape_auc_gain[2].toFixed(3)}): better ranking overall, not clearly a better top 10%.` },
  ], { x: 0.55, y: 6.3, w: 12.2, h: 0.7, fontSize: 16 });
  s.addNotes(NARR[NOTE++].en);
}

// ---------------------------------------------------------------- 8 analyst workflow + limits
{
  const s = slideOf("FULL", "Use", "What an analyst gets", "A review list for each team, each match");
  const rows = facts.review_top8.slice(0, 6);
  const head = ["#", "Match clock", "Score", "What happened next"].map((t) => ({ text: t, options: { color: TEXT2, fontSize: 14, fill: { color: HEX.bg } } }));
  const body = rows.map((r, i) => {
    const att = r.y_main === 1;
    return [String(i + 1), r.time_start.split(".")[0], String(r0(100 * r.score)),
      att ? `Attempt (${r.furthest_line_break === "last" ? "last" : "second-last"} line)` : "No attempt"]
      .map((t, j) => ({ text: t, options: { fontSize: 18, color: j === 3 && att ? GEOM : TEXT, fill: { color: i % 2 ? HEX.bg : HEX.bg2 } } }));
  });
  s.addTable([head, ...body], { x: 0.55, y: 2.0, w: 6.6, colW: [0.5, 1.6, 0.9, 3.6], rowH: 0.52, border: { type: "none" },
    fontFace: THEME.bodyFontFace, margin: [0.03, 0.1, 0.03, 0.1], valign: "middle", objectName: "review-list" });
  tb(s, `${HI.defend}'s defence v ${HI.attack}, a test match. Full list (top 10% = ${N.team_list_size} moments): ${N.team_list_hits} attempts, ${r0(100 * N.team_list_hits / N.team_list_size)}%. Team average: ${r0(100 * N.team_rate)}%.`,
    { x: 0.55, y: 5.9, w: 6.6, h: 0.7, fontSize: 15, color: TEXT2 });
  tb(s, "LIMITS", { x: 7.75, y: 2.0, w: 5.0, h: 0.3, fontSize: 13, color: TEXT2, charSpacing: 2 });
  tb(s, [
    { text: "Ranks attempts, not whether the pass works.", options: { bullet: true, breakLine: true } },
    { text: "Scores are not calibrated probabilities.", options: { bullet: true, breakLine: true } },
    { text: "20 matches, one league; only organised defence.", options: { bullet: true, breakLine: true } },
    { text: "Off-camera players have estimated positions.", options: { bullet: true } },
  ], { x: 7.75, y: 2.4, w: 5.0, h: 2.4, fontSize: 16, paraSpaceAfter: 8 });
  tb(s, "NEXT STEP", { x: 7.75, y: 4.95, w: 5.0, h: 0.3, fontSize: 13, color: TEXT2, charSpacing: 2 });
  tb(s, "Model when the attempt comes, not only if it comes (a time-to-event model).", { x: 7.75, y: 5.3, w: 5.0, h: 0.8, fontSize: 16 });
  s.addNotes(NARR[NOTE++].en);
}

// ---------------------------------------------------------------- 9 open source + close
{
  const s = slideOf("FULL", "Close", "Open source  ·  MIT licence", "Three pieces you can reuse");
  const code = [
    "from acup import evaluate as V",
    "from acup.pipeline import build_dataset",
    "from acup.api import generate_analyst_queue",
    "",
    "df, _, _ = build_dataset()",
    "test = df.match_id.isin(V.HELD_OUT)",
    'model = V.fit("M5", df[~test])',
    "queue = generate_analyst_queue(df[test],",
    "    V.predict(model, df[test]), budget=0.10)",
  ].join("\n");
  s.addShape(pres.shapes.RECTANGLE, { x: 0.55, y: 2.0, w: 6.9, h: 3.3, fill: { color: HEX.bg2 }, line: { color: HEX.bg2, width: 0 }, objectName: "code-bg" });
  tb(s, code, { x: 0.85, y: 2.2, w: 6.4, h: 2.9, fontSize: 16, fontFace: "Consolas", color: TEXT, lineSpacingMultiple: 1.1 });
  const mods = [
    ["Find the lines", "linebreak.assign_lines"],
    ["Describe the block", "extended.extended_features"],
    ["Build the review list", "api.generate_analyst_queue"],
  ];
  mods.forEach(([d, f], i) => {
    tb(s, d, { x: 8.0, y: 2.1 + i * 1.1, w: 4.8, h: 0.4, fontSize: 24, color: TEXT, fontFace: THEME.headFontFace });
    tb(s, f, { x: 8.0, y: 2.55 + i * 1.1, w: 4.8, h: 0.3, fontSize: 14, fontFace: "Consolas", color: DEF });
  });
  tb(s, "Don't watch everything. Start with the right moments.", { x: 0.55, y: 5.7, w: 12.2, h: 0.7, fontSize: 32, color: GEOM, fontFace: THEME.headFontFace });
  tb(s, "Code, notebook and README: link in the video description.", { x: 0.55, y: 6.5, w: 12.2, h: 0.4, fontSize: 15, color: TEXT2 });
  s.addNotes(NARR[NOTE++].en);
}

(async () => {
  const out = process.argv[2] || path.join(ROOT, "Analytics_Cup_2_Final.pptx");
  await pres.writeFile({ fileName: out });
  if (APPLY_THEME) { const { applyTheme } = require(APPLY_THEME); await applyTheme(out, THEME); }
  console.log("wrote", out);
})();
