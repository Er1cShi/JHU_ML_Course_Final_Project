// Editable deck: every text is a native text box, the pipeline is native shapes,
// result plots are native PowerPoint charts, MNIST samples are individual pictures.
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");
const JSZip = require("jszip");
// pptxgenjs writes Office's stock palette into the theme; overwrite it with THEME.colors
async function applyTheme(file, theme) {
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const f = "ppt/theme/theme1.xml";
  let xml = await zip.file(f).async("string");
  for (const [k, v] of Object.entries(theme.colors)) {
    xml = xml.replace(new RegExp(`<a:${k}>[\\s\\S]*?</a:${k}>`), `<a:${k}><a:srgbClr val="${v}"/></a:${k}>`);
  }
  xml = xml.replace(/<a:clrScheme name="[^"]*"/, `<a:clrScheme name="${theme.name}"`);
  zip.file(f, xml);
  const out = new JSZip(); // copy files only, so the package has no folder entries
  for (const [name, entry] of Object.entries(zip.files)) if (!entry.dir) out.file(name, await entry.async("nodebuffer"), { createFolders: false });
  fs.writeFileSync(file, await out.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "data.json")));
const TILE = (n) => path.join(__dirname, "tiles", n);
const OUT = process.argv[2] || "deck.pptx";

const THEME = {
  name: "Shortcut Learning",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14213D", lt1: "FFFFFF", dk2: "4A5568", lt2: "EEF1F5",
    accent1: "2A78D6", accent2: "EB6834", accent3: "1BAF7A",
    accent4: "B86A0B", accent5: "2459A8", accent6: "8A96AB",
    hlink: "2459A8", folHlink: "6B4FA0",
  },
};
const HEX = { ink: "14213D", muted: "4A5568", faint: "6B7280", grid: "E1E4EA",
  erm: "2A78D6", gb: "EB6834", stable: "1BAF7A", theory: "8A96AB", amber: "B86A0B", navy: "2459A8" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "When More Data Does Not Help";
const C = pres.SchemeColor;

// ---------- layouts ----------
const W = 13.333, M = 0.6;
pres.defineSlideMaster({
  title: "Content", background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: M, y: 0.45, w: W - 2 * M, h: 0.4, fontSize: 16, bold: true, color: C.accent5, charSpacing: 2, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.85, w: W - 2 * M, h: 0.95, fontSize: 40, bold: true, color: C.text1, margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
  slideNumber: { x: W - M - 0.6, y: 6.95, w: 0.6, h: 0.3, fontSize: 14, color: C.accent6, align: "right" },
});
pres.defineSlideMaster({
  title: "Dark", background: { color: THEME.colors.dk1 },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: M, y: 0.45, w: W - 2 * M, h: 0.4, fontSize: 16, bold: true, color: "F0A64A", charSpacing: 2, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.85, w: W - 2 * M, h: 0.95, fontSize: 40, bold: true, color: C.background1, margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
  slideNumber: { x: W - M - 0.6, y: 6.95, w: 0.6, h: 0.3, fontSize: 14, color: C.accent6, align: "right" },
});
pres.defineSlideMaster({ title: "Cover", background: { color: THEME.colors.dk1 } });

const tb = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, margin: 0, fontSize: 22, color: C.text1, valign: "top" }, o));
const card = (s, x, y, w, h, fill, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
const head = (s, eyebrow, title) => { s.addText(eyebrow, { placeholder: "eyebrow" }); s.addText(title, { placeholder: "title" }); };

const axisFont = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontSize: 16, valAxisLabelFontSize: 16,
  catAxisTitleColor: HEX.muted, valAxisTitleColor: HEX.muted, catAxisTitleFontSize: 16, valAxisTitleFontSize: 16,
  valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" }, legendFontSize: 16, legendColor: HEX.muted,
  titleColor: HEX.ink, titleFontSize: 18 };
// ===================== MAIN TALK (8 slides, ~6 min) =====================
const lineChart = (s, groups, o) => s.addChart(groups, Object.assign({}, axisFont, o));
const fmtA = (arr) => arr.map((a) => (Math.abs(a - 1.8889) < 1e-3 ? "1.89" : String(a)));

// 1 cover
pres.addSection({ title: "Talk" });
let s = pres.addSlide({ masterName: "Cover", sectionTitle: "Talk" });
tb(s, "JHU MACHINE LEARNING · FINAL PROJECT · FALL 2026", { x: M + 0.2, y: 0.9, w: 8, h: 0.4, fontSize: 16, bold: true, color: "F0A64A", charSpacing: 2 });
tb(s, "When more data\ndoes not help", { x: M + 0.2, y: 2.0, w: 7.6, h: 2.2, fontSize: 54, bold: true, color: C.background1, fontFace: "+mj-lt" });
tb(s, "A closed-form account of shortcut learning and reweighting", { x: M + 0.2, y: 4.35, w: 7.2, h: 1.0, fontSize: 26, color: "BCC6D6" });
tb(s, "[Author 1] · [Author 2] · [Author 3]", { x: M + 0.2, y: 6.2, w: 7.4, h: 0.5, fontSize: 20, color: "BCC6D6" });
[["y1_a1_1.png", "label 1 · dark"], ["y-1_a-1_2.png", "label 0 · light"], ["y1_a-1_0.png", "label 1 · light"], ["y-1_a1_0.png", "label 0 · dark"]].forEach((t, i) => {
  const x = 8.6 + (i % 2) * 2.15, y = 1.7 + Math.floor(i / 2) * 2.45;
  s.addImage({ path: TILE(t[0]), x, y, w: 1.85, h: 1.85, altText: "MNIST digit with corner marker", objectName: "cover sample " + (i + 1) });
  tb(s, t[1], { x, y: y + 1.92, w: 1.85, h: 0.35, fontSize: 14, color: "8A96AB", align: "center" });
});
s.addNotes("(about 15 s) Hi everyone. Our project asks why a model that looks great on its test set can fail when one cue in the data changes, and whether we can predict how much a fix helps.");

// 2 motivation: what is a shortcut
s = pres.addSlide({ masterName: "Content", sectionTitle: "Talk" });
head(s, "MOTIVATION", "A model scores 95% by reading the wrong cue");
tb(s, "Training data: MNIST 0s and 1s + a corner square we added", { x: M, y: 1.95, w: 5.5, h: 0.45, fontSize: 16, color: C.text2 });
tb(s, "dark square", { x: 1.85, y: 2.45, w: 1.9, h: 0.4, fontSize: 17, bold: true, align: "center" });
tb(s, "light square", { x: 3.95, y: 2.45, w: 1.9, h: 0.4, fontSize: 17, bold: true, align: "center" });
// cells: [row label, tile, share, common?] -- only examples whose digit matches the label
[[0, 0, "y1_a1_1.png", true], [0, 1, "y1_a-1_0.png", false], [1, 0, "y-1_a1_0.png", false], [1, 1, "y-1_a-1_2.png", true]].forEach(([r, c, f, common]) => {
  const x = 2.0 + c * 2.1, y = 2.9 + r * 1.95;
  s.addShape(pres.shapes.RECTANGLE, { x: x - 0.05, y: y - 0.05, w: 1.55, h: 1.55, fill: { color: "FFFFFF" }, line: { color: "C9CFD8", width: 1 }, objectName: `frame ${r}${c}` });
  s.addImage({ path: TILE(f), x, y, w: 1.45, h: 1.45, altText: (r ? "label 0" : "label 1") + (c ? ", light square" : ", dark square"), objectName: `grid ${r}${c}` });
  tb(s, common ? "47.5% · common" : "2.5% · rare", { x: x - 0.25, y: y + 1.48, w: 1.95, h: 0.35, fontSize: 15, bold: !common, color: common ? C.accent5 : C.accent4, align: "center" });
});
tb(s, "label 1", { x: M, y: 3.4, w: 1.2, h: 0.45, fontSize: 18, bold: true });
tb(s, "label 0", { x: M, y: 5.35, w: 1.2, h: 0.45, fontSize: 18, bold: true });
card(s, 6.3, 1.95, 6.43, 4.85, "EEF1F5", "motivation card");
tb(s, "In training, guessing the label from…", { x: 6.65, y: 2.2, w: 5.8, h: 0.5, fontSize: 22, bold: true });
tb(s, [{ text: "the square → ", options: {} }, { text: "95% correct", options: { bold: true, color: C.accent4 } }], { x: 6.65, y: 2.72, w: 5.8, h: 0.45, fontSize: 22 });
tb(s, [{ text: "the digit → ", options: {} }, { text: "75% correct", options: { bold: true, color: C.accent5 } }], { x: 6.65, y: 3.17, w: 5.8, h: 0.45, fontSize: 22 });
tb(s, "(we mislabeled 25% of images on purpose)", { x: 6.65, y: 3.62, w: 5.8, h: 0.35, fontSize: 15, color: C.text2 });
tb(s, [{ text: "At test time", options: { bold: true, breakLine: true } }, { text: "we swap the square colors. A normal CNN:" }], { x: 6.65, y: 4.1, w: 5.8, h: 0.8, fontSize: 22 });
tb(s, "95% → 10%", { x: 6.65, y: 4.85, w: 5.8, h: 0.95, fontSize: 56, bold: true, color: C.accent4 });
tb(s, [{ text: "Shortcut", options: { bold: true } }, { text: " = a feature that predicts the label in training but not after deployment." }], { x: 6.65, y: 5.85, w: 5.8, h: 0.85, fontSize: 18, color: C.text2 });
s.addNotes("(about 50 s) Here is the problem. These are MNIST zeros and ones, and we added a small square in the corner. On the left are the four kinds of training images. A one with a dark square and a zero with a light square are common, 95 percent together; the other two combinations are rare. So the square alone predicts the label 95 percent of the time. If you guess the label from the digit, you are right only 75 percent of the time, because we deliberately mislabeled a quarter of the images. So for the model, the square is both easier to see and more reliable than the digit. A normally trained CNN learns the square. When we swap the square colors at test time, accuracy drops from 95 to 10 percent. A feature like this, which works in training but not after deployment, is called a shortcut.");

// 3 questions + toy model
s = pres.addSlide({ masterName: "Content", sectionTitle: "Talk" });
head(s, "OUR QUESTIONS AND APPROACH", "A toy version we can solve exactly");
tb(s, [{ text: "Q1  ", options: { bold: true, color: C.accent5 } }, { text: "Does more training data fix it?", options: { breakLine: true } },
  { text: "Q2  ", options: { bold: true, color: C.accent5 } }, { text: "How much does the standard fix (reweighting) help, and can we predict it before training?" }],
  { x: M, y: 1.95, w: 12.1, h: 1.25, fontSize: 22, paraSpaceAfter: 6 });
card(s, M, 3.3, 5.9, 1.6, "E3ECFA", "real signal card");
tb(s, [{ text: "Real signal ", options: { bold: true, color: C.accent5 } }, { text: "(like the digit)", options: { color: C.text2, fontSize: 18 } }], { x: M + 0.3, y: 3.42, w: 5.3, h: 0.5, fontSize: 24 });
tb(s, [{ text: "Blurry but honest. ", options: { bold: true } }, { text: "Hard to read, so it is right only 84% of the time, but that never changes." }], { x: M + 0.3, y: 3.95, w: 5.3, h: 0.9, fontSize: 18 });
card(s, 6.83, 3.3, 5.9, 1.6, "FBEFDC", "shortcut card");
tb(s, [{ text: "Shortcut ", options: { bold: true, color: C.accent4 } }, { text: "(like the corner square)", options: { color: C.text2, fontSize: 18 } }], { x: 7.13, y: 3.42, w: 5.3, h: 0.5, fontSize: 24 });
tb(s, [{ text: "Clear but can switch sides. ", options: { bold: true } }, { text: "Always easy to read, but right only a fraction p of the time." }], { x: 7.13, y: 3.95, w: 5.3, h: 0.9, fontSize: 18 });
tb(s, [{ text: "p", options: { bold: true, italic: true, color: C.accent4 } }, { text: " = how often the shortcut agrees with the label. We change p to simulate a new environment:" }], { x: M, y: 5.1, w: 12.1, h: 0.5, fontSize: 19 });
[["p = 0.95", "training: shortcut right 95%", "FBEFDC"], ["p = 0.5", "test: shortcut is a coin flip", "EEF1F5"], ["p = 0.1", "test: shortcut flipped, right 10%", "EEF1F5"]].forEach((c, k) => {
  const x = M + k * 4.07;
  card(s, x, 5.7, 3.9, 1.1, c[2], "p chip " + (k + 1));
  tb(s, c[0], { x: x + 0.2, y: 5.78, w: 3.5, h: 0.42, fontSize: 20, bold: true, fontFace: "Courier New" });
  tb(s, c[1], { x: x + 0.2, y: 6.2, w: 3.5, h: 0.55, fontSize: 16, color: C.text2 });
});
s.addNotes("(about 45 s) We ask two questions. One: does more data fix this? Two: how much does the standard fix, reweighting, help, and can we predict it before training? To answer exactly, we built a toy version with two features. The real signal, like the digit, is blurry but honest: it is right 84 percent of the time, and that never changes. The shortcut, like the square, is always clear but can switch sides. The number p says how often the shortcut agrees with the label. In training p is 0.95, so it is right 95 percent of the time. At test time we change p: at 0.5 it is a coin flip, at 0.1 it is flipped. Because we wrote down the distribution, we can compute the best possible accuracy and check every experiment against it.");

// 4 finding 1
s = pres.addSlide({ masterName: "Content", sectionTitle: "Talk" });
head(s, "FINDING 1", "More data does not help");
{
  const md = D.moredata.reversed, labels = ["500", "2000", "8000"];
  lineChart(s, [
    { type: pres.charts.LINE, data: [{ name: "Normal training", labels, values: md.erm }, { name: "Real signal only", labels, values: md.stable_only }],
      options: { chartColors: [HEX.erm, HEX.stable], lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 11 } },
    { type: pres.charts.LINE, data: [{ name: "Our theory", labels, values: md.theory }], options: { chartColors: [HEX.theory], lineDash: "dash", lineSize: 2.5, lineDataSymbol: "none" } },
  ], { x: M, y: 1.95, w: 7.0, h: 4.9, showTitle: true, title: "Accuracy on the flipped test set", showLegend: true, legendPos: "b",
    valAxisMinVal: 0.2, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0%", showCatAxisTitle: true, catAxisTitle: "number of training examples", objectName: "flipped accuracy vs n" });
}
tb(s, "Why?", { x: 8.0, y: 2.0, w: 4.75, h: 0.5, fontSize: 24, bold: true, color: C.accent5 });
tb(s, "In training, the shortcut really is useful. So even the best possible model for the training data relies on it.", { x: 8.0, y: 2.55, w: 4.75, h: 1.6, fontSize: 20 });
tb(s, "More data only lets the model learn this reliance more precisely.", { x: 8.0, y: 4.2, w: 4.75, h: 1.0, fontSize: 20 });
tb(s, [{ text: "Theory: 39%   Measured: 37–39%", options: { bold: true, color: C.accent4 } }], { x: 8.0, y: 5.4, w: 4.75, h: 0.5, fontSize: 20 });
tb(s, "Over 81 settings, theory and experiment differ by 0.2 points on average.", { x: 8.0, y: 5.95, w: 4.75, h: 0.8, fontSize: 17, color: C.text2 });
s.addNotes("(about 45 s) First finding: more data does not help. The blue line is normal training, tested on the flipped data. From 500 to 8000 examples it stays near 39 percent, exactly on our theory line. Why? In training, the shortcut really is useful, so even the best possible model for the training data relies on it. We can show this in closed form. More data only lets the model learn that reliance more precisely. The green line uses only the real signal and gets 84 percent. Over 81 settings, theory and experiment differ by 0.2 points on average.");

// 5 finding 2: reweighting = new world
s = pres.addSlide({ masterName: "Content", sectionTitle: "Talk" });
head(s, "FINDING 2 · OUR MAIN IDEA", "Reweighting = training in a different world");
tb(s, "The standard fix gives the rare examples (where the shortcut is wrong) more weight. We add a dial α:", { x: M, y: 1.95, w: 12.1, h: 0.85, fontSize: 21 });
s.addTable([
  [{ text: "dial α", options: { bold: true, color: HEX.muted } }, { text: "what it means", options: { bold: true, color: HEX.muted } }, { text: "weight: rare / common", options: { bold: true, color: HEX.muted } }, { text: "shortcut agrees (reweighted)", options: { bold: true, color: HEX.muted } }],
  ["0", "normal training", "1  /  1", { text: "95%", options: { bold: true, color: HEX.amber } }],
  ["1", "standard fix: balance the groups", "10  /  0.53", { text: "50%  (useless)", options: { bold: true, color: HEX.navy } }],
  ["1.89", "over-balance", "18  /  0.10", { text: "10%  (flipped)", options: { bold: true, color: HEX.navy } }],
], { x: M, y: 2.85, w: 12.1, colW: [1.4, 4.2, 2.9, 3.6], fontSize: 20, fontFace: "+mn-lt", color: HEX.ink, border: { type: "solid", pt: 0.75, color: HEX.grid }, rowH: 0.55, objectName: "dial table" });
card(s, M, 5.6, 12.1, 1.25, "E3ECFA", "key formula");
tb(s, [{ text: "Key insight: ", options: { bold: true } }, { text: "reweighted data looks exactly like a new world with shortcut agreement" }], { x: M + 0.3, y: 5.68, w: 11.5, h: 0.5, fontSize: 20 });
tb(s, "p_α = p − α·(p − ½)      a straight line in α", { x: M + 0.3, y: 6.15, w: 11.5, h: 0.6, fontSize: 26, bold: true, color: C.accent5, fontFace: "Courier New" });
s.addNotes("(about 60 s) The standard fix is reweighting: give more weight to the rare examples where the shortcut is wrong. We add a dial alpha. At zero it is normal training. At one it is the standard fix, which balances the groups; the rare examples get about ten times the weight. Our key observation: because the total weight stays the same, the reweighted data looks exactly like a different world in which the shortcut agrees with the label p-alpha of the time, and p-alpha is a straight line in alpha. At alpha one the shortcut becomes useless, 50 percent. If we turn the dial further, to 1.89, the reweighted world has the shortcut flipped. This simple formula lets us reuse our accuracy theory for any alpha.");

// 6 finding 2 result: predictable trade-off
s = pres.addSlide({ masterName: "Content", sectionTitle: "Talk" });
head(s, "FINDING 2 · RESULT", "So the effect of reweighting is predictable");
{
  const fr = D.frontier, al = fmtA(fr.alpha);
  lineChart(s, [
    { type: pres.charts.LINE, data: [{ name: "Normal test set", labels: al, values: fr.id }, { name: "Flipped test set", labels: al, values: fr.reversed }], options: { chartColors: [HEX.erm, HEX.amber], lineSize: 0, lineDataSymbol: "circle", lineDataSymbolSize: 13 } },
    { type: pres.charts.LINE, data: [{ name: "Theory", labels: al, values: fr.id_th }, { name: "Theory ", labels: al, values: fr.reversed_th }], options: { chartColors: [HEX.theory, "C9A46A"], lineDash: "dash", lineSize: 2.5, lineDataSymbol: "none" } },
  ], { x: M, y: 1.95, w: 7.4, h: 4.9, showTitle: true, title: "Dots = experiment, dashes = theory", showLegend: true, legendPos: "b",
    valAxisMinVal: 0.4, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0%", showCatAxisTitle: true, catAxisTitle: "dial α  (0 = normal, 1 = standard fix)", objectName: "alpha tradeoff chart" });
}
tb(s, "Turning the dial trades accuracy on normal data for robustness to flipping.", { x: 8.4, y: 2.0, w: 4.35, h: 1.25, fontSize: 20 });
tb(s, "Standard fix (α = 1)", { x: 8.4, y: 3.4, w: 4.35, h: 0.45, fontSize: 18, color: C.text2 });
tb(s, "84% on both", { x: 8.4, y: 3.8, w: 4.35, h: 0.7, fontSize: 32, bold: true, color: C.text1 });
tb(s, "If flipping is expected (α = 1.89)", { x: 8.4, y: 4.7, w: 4.35, h: 0.45, fontSize: 18, color: C.text2 });
tb(s, "93% on flipped", { x: 8.4, y: 5.1, w: 4.35, h: 0.7, fontSize: 32, bold: true, color: C.accent4 });
tb(s, "Best dial for a test world q: α* = (p − q)/(p − ½), can be > 1", { x: 8.4, y: 5.95, w: 4.35, h: 0.85, fontSize: 16, color: C.text2 });
s.addNotes("(about 50 s) Plugging p-alpha into our accuracy formula predicts the whole curve before training. The dashes are theory, the dots are experiments, and they match. Blue is accuracy on normal test data, orange on flipped test data. Turning the dial trades one for the other. The standard fix, alpha one, gets 84 percent on both. But if you expect the shortcut to flip, the formula says turn the dial past one, and at 1.89 you get 93 percent on the flipped data. In general the best dial for a test world q is p minus q over p minus one half.");

// 7 finding 3: MNIST
s = pres.addSlide({ masterName: "Content", sectionTitle: "Talk" });
head(s, "FINDING 3 · REAL IMAGES", "The same formula predicts what a CNN looks at");
{
  const mn = D.mnist, ml = fmtA(mn.alpha);
  lineChart(s, [
    { type: pres.charts.LINE, data: [{ name: "Normal test set", labels: ml, values: mn.id }, { name: "Flipped test set", labels: ml, values: mn.reversed }], options: { chartColors: [HEX.erm, HEX.amber], lineSize: 0, lineDataSymbol: "circle", lineDataSymbolSize: 13 } },
    { type: pres.charts.LINE, data: [{ name: "Predicted", labels: ml, values: mn.id_th }, { name: "Predicted ", labels: ml, values: mn.reversed_th }], options: { chartColors: [HEX.theory, "C9A46A"], lineDash: "dash", lineSize: 2.5, lineDataSymbol: "none" } },
  ], { x: M, y: 1.95, w: 7.3, h: 4.9, showTitle: true, title: "MNIST, small CNN (mean of 3 runs)", showLegend: true, legendPos: "b",
    valAxisMinVal: 0, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0%", showCatAxisTitle: true, catAxisTitle: "dial α", objectName: "mnist alpha chart" });
}
tb(s, "The CNN follows whichever cue is more reliable in the reweighted data:", { x: 8.3, y: 2.0, w: 4.45, h: 1.0, fontSize: 19 });
s.addTable([
  [{ text: "α < 0.44", options: {} }, { text: "square", options: { color: HEX.amber, bold: true } }],
  ["0.44 – 1.56", { text: "digit", options: { color: HEX.navy, bold: true } }],
  ["α > 1.56", { text: "flipped square", options: { color: HEX.amber, bold: true } }],
], { x: 8.3, y: 3.1, w: 4.45, colW: [1.85, 2.6], fontSize: 20, fontFace: "+mn-lt", color: HEX.ink, border: { type: "solid", pt: 0.75, color: HEX.grid }, rowH: 0.55, objectName: "switch table" });
tb(s, "Matches well away from the switch points; near them the switch is gradual.", { x: 8.3, y: 5.0, w: 4.45, h: 1.3, fontSize: 18, color: C.text2 });
s.addNotes("(about 45 s) Does this hold for a real neural network? Back to MNIST. The CNN reads the digit almost perfectly, so it really chooses between two cues: the digit, right 75 percent of the time, and the square. It should follow whichever cue is more reliable in the reweighted data. Our formula predicts the switch points: it follows the square below 0.44, the digit between 0.44 and 1.56, and the flipped square above. The dots follow the prediction well away from those points; near them the switch is gradual rather than sudden.");

// 8 takeaways
s = pres.addSlide({ masterName: "Dark", sectionTitle: "Talk" });
head(s, "TAKEAWAYS", "What we learned");
["More data cannot fix a shortcut: relying on it is optimal for the training data.",
 "Reweighting = training in a new world (p_α = p − α(p − ½)), so its effect is predictable.",
 "The standard fix is best only if the shortcut becomes useless; if it may flip, over-balance."].forEach((t, i) => {
  const y = 2.0 + i * 1.05;
  s.addShape(pres.shapes.OVAL, { x: M, y: y + 0.12, w: 0.6, h: 0.6, fill: { color: "F0A64A" }, line: { color: "F0A64A" }, objectName: "number " + (i + 1) });
  tb(s, String(i + 1), { x: M, y: y + 0.12, w: 0.6, h: 0.6, fontSize: 22, bold: true, color: C.text1, align: "center", valign: "middle" });
  tb(s, t, { x: M + 0.95, y, w: 11.2, h: 0.85, fontSize: 23, color: C.background1, valign: "middle" });
});
tb(s, "Open questions", { x: M, y: 5.3, w: 6, h: 0.5, fontSize: 22, bold: true, color: "F0A64A" });
tb(s, "What if we don't know which examples are rare? Several shortcuts at once? Why is the CNN switch gradual?", { x: M, y: 5.8, w: 12, h: 0.6, fontSize: 20, color: "BCC6D6" });
tb(s, "Thank you, questions and suggestions welcome", { x: M, y: 6.6, w: 9, h: 0.45, fontSize: 18, color: "8A96AB" });
s.addNotes("(about 30 s) Three takeaways. More data cannot fix a shortcut, because relying on it is optimal for the training data. Reweighting works by creating a new world, so its effect can be computed in advance. And the standard fix is only best if the shortcut becomes useless; if it may flip, you should over-balance. Open questions: what if we do not know which examples are rare, what about several shortcuts, and why the CNN switches gradually. Thank you.");


// ===================== BACKUP (for Q&A) =====================
pres.addSection({ title: "Backup" });
s = pres.addSlide({ masterName: "Content", sectionTitle: "Backup" });
head(s, "BACKUP · MATH", "Bayes-optimal rule and its accuracy");
tb(s, "Model:  Xs = Y + N(0, 1),   Xz = A + 0.2·N(0, 1),   A = Y w.p. p, else −Y", { x: M, y: 2.0, w: 12.1, h: 0.6, fontSize: 22, fontFace: "Courier New" });
tb(s, "Bayes log-odds in training env p (c = log(p/(1−p))):", { x: M, y: 2.9, w: 12, h: 0.5, fontSize: 20, color: C.text2 });
tb(s, [{ text: "2·xs + " }, { text: "c·sign(xz)", options: { color: C.accent4, bold: true } }], { x: M, y: 3.4, w: 12, h: 0.7, fontSize: 32, fontFace: "Courier New" });
tb(s, "Accuracy in a test env q:", { x: M, y: 4.4, w: 12, h: 0.5, fontSize: 20, color: C.text2 });
tb(s, "Acc(p, q) = q·Φ(1 + c/2) + (1 − q)·Φ(1 − c/2)", { x: M, y: 4.9, w: 12, h: 0.7, fontSize: 28, fontFace: "Courier New" });
tb(s, "No n anywhere: p = 0.95 gives 0.958 (q = 0.95) and 0.394 (q = 0.1). Real signal only: Φ(1) = 0.841. Proofs in the report appendix.", { x: M, y: 5.9, w: 12, h: 0.9, fontSize: 18, color: C.text2 });
s.addNotes("Backup for Q&A: the closed-form result behind Finding 1.");

s = pres.addSlide({ masterName: "Dark", sectionTitle: "Backup" });
head(s, "BACKUP · VALIDATION", "Reweight the validation set too");
tb(s, "Choosing the regularization strength on an unweighted validation set picks the strongest penalty for every α > 1, partly undoing the reweighting.", { x: M, y: 2.0, w: 11.5, h: 1.3, fontSize: 24, color: "BCC6D6" });
[["0.059", "largest gap to theory, unweighted validation (n = 8000)", "F0A64A"], ["0.013", "largest gap with the same weights in validation", "8FB8F0"]].forEach((v, i) => {
  const x = M + i * 6.0;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 3.7, w: 5.6, h: 2.8, rectRadius: 0.12, fill: { color: "1F2E52" }, line: { color: "1F2E52" }, objectName: "stat card " + (i + 1) });
  tb(s, v[0], { x: x + 0.4, y: 3.95, w: 4.8, h: 1.4, fontSize: 80, bold: true, color: v[2] });
  tb(s, v[1], { x: x + 0.4, y: 5.4, w: 4.8, h: 0.9, fontSize: 20, color: "BCC6D6" });
});
s.addNotes("Backup for Q&A: details of the validation finding.");

s = pres.addSlide({ masterName: "Content", sectionTitle: "Backup" });
head(s, "BACKUP · DATA", "What the synthetic data looks like");
function scatter(env, title, x) {
  const pts = D.scatter[env];
  s.addChart(pres.charts.SCATTER, [{ name: "Xs", values: pts.map((p) => p[0]) }, { name: "Y = +1", values: pts.map((p) => (p[2] > 0 ? p[1] : null)) }, { name: "Y = −1", values: pts.map((p) => (p[2] < 0 ? p[1] : null)) }], Object.assign({}, axisFont, {
    x, y: 1.95, w: 5.9, h: 4.95, lineSize: 0, lineDataSymbol: "circle", lineDataSymbolSize: 7, chartColors: [HEX.erm, HEX.gb], showTitle: true, title, showLegend: true, legendPos: "b",
    showCatAxisTitle: true, catAxisTitle: "Xs (stable)", showValAxisTitle: true, valAxisTitle: "Xz (shortcut)", valAxisMinVal: -2, valAxisMaxVal: 2, catAxisMinVal: -4, catAxisMaxVal: 4, catAxisLabelPos: "low", valAxisLabelPos: "low", objectName: "scatter " + env }));
}
scatter("train", "Training env (p = 0.95)", M);
scatter("rev", "Reversed test env (p = 0.1)", 6.83);
s.addNotes("Backup: in training the shortcut Xz separates the classes almost perfectly; in the reversed environment it points the wrong way.");

s = pres.addSlide({ masterName: "Content", sectionTitle: "Backup" });
head(s, "BACKUP · ALL ENVIRONMENTS", "Accuracy vs n in three test environments (p = 0.95)");
[["id", "In-dist. (q = 0.95)"], ["no_corr", "No corr. (q = 0.5)"], ["reversed", "Reversed (q = 0.1)"]].forEach((e, i) => {
  const md = D.moredata[e[0]], labels = ["500", "2000", "8000"];
  lineChart(s, [
    { type: pres.charts.LINE, data: [{ name: "ERM", labels, values: md.erm }, { name: "GB", labels, values: md.group_balanced }, { name: "Stable", labels, values: md.stable_only }], options: { chartColors: [HEX.erm, HEX.gb, HEX.stable], lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 9 } },
    { type: pres.charts.LINE, data: [{ name: "Theory", labels, values: md.theory }], options: { chartColors: [HEX.theory], lineDash: "dash", lineSize: 2.5, lineDataSymbol: "none" } },
  ], { x: M + i * 4.1, y: 1.95, w: 3.95, h: 4.95, showTitle: true, title: e[1], showLegend: true, legendPos: "b",
    valAxisMinVal: 0.3, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", objectName: "accuracy vs n " + e[0] });
});
s.addNotes("Backup: all three test environments; ERM lines are flat in n and sit on the theory lines.");

s = pres.addSlide({ masterName: "Content", sectionTitle: "Backup" });
head(s, "BACKUP · CODE", "Every number is checked against theory");
const box = (x, y, w, h, title, sub, fill, line, name) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: line, width: 1.25 }, objectName: name });
  tb(s, [{ text: title, options: { bold: true, fontFace: "Courier New", fontSize: 15, breakLine: true } }, { text: sub, options: { fontSize: 13, color: HEX.muted } }], { x: x + 0.08, y: y + 0.06, w: w - 0.16, h: h - 0.12, valign: "middle", align: "center" });
};
const arrow = (x1, y1, x2, y2) => s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001, flipV: y2 < y1, line: { color: "8A96AB", width: 1.5, endArrowType: "triangle" } });
const B = ["E3ECFA", "2459A8"], A = ["FBEFDC", "B86A0B"], G = ["E1F2E7", "2E7D4F"], N = ["F4F5F7", "8A96AB"];
box(0.6, 2.0, 2.1, 0.95, "data.py", "data generator", ...B, "data.py");
box(0.6, 3.25, 2.1, 0.95, "models.py", "ERM / GB / α", ...B, "models.py");
box(0.6, 4.5, 2.1, 0.95, "metrics.py", "acc, worst group", ...B, "metrics.py");
box(3.2, 3.25, 2.6, 0.95, "run_experiments.py", "E1–E3, 10 seeds", ...B, "run_experiments.py");
box(3.2, 2.0, 2.6, 0.95, "theory.py", "closed form", ...A, "theory.py");
box(3.2, 5.15, 2.6, 0.95, "mnist_shortcut.py", "E4, small CNN", ...A, "mnist_shortcut.py");
box(6.3, 3.25, 2.0, 0.95, "results/*.csv", "per-model rows", ...N, "results csv");
box(6.3, 5.15, 2.0, 0.95, "e4_mnist.csv", "per-model rows", ...N, "e4 csv");
box(8.8, 3.25, 2.0, 0.95, "analysis.py", "summary", ...G, "analysis.py");
box(8.8, 5.15, 2.0, 0.95, "figures/", "fig0 – fig6", ...G, "figures");
arrow(2.7, 2.47, 3.2, 3.5); arrow(2.7, 3.72, 3.2, 3.72); arrow(2.7, 4.97, 3.2, 3.95);
arrow(5.8, 3.72, 6.3, 3.72); arrow(5.8, 5.62, 6.3, 5.62); arrow(8.3, 3.72, 8.8, 3.72); arrow(8.3, 5.62, 8.8, 3.95);
arrow(9.8, 4.2, 9.8, 5.15); arrow(4.5, 2.95, 4.5, 3.25); arrow(5.8, 2.47, 9.3, 3.25);
tb(s, "1,254 models · ~6 min on a laptop CPU · fixed seeds · code on GitHub", { x: M, y: 6.45, w: 12, h: 0.45, fontSize: 18, color: C.text2 });
s.addNotes("Backup: code architecture.");
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
