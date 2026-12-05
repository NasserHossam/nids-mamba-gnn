const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.APPLY_THEME || "./apply_theme.js");

const OUT = process.argv[2];
const HEX = { ink: "1E272C", slate: "37474F", grey: "8A979E", light: "EEF1F2", white: "FFFFFF",
              amber: "E39B2D", teal: "2A8C82", red: "C0504D" };
const THEME = {
  name: "NIDS Signal", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: HEX.ink, lt1: HEX.white, dk2: HEX.slate, lt2: HEX.light,
            accent1: HEX.amber, accent2: HEX.teal, accent3: HEX.grey, accent4: HEX.red,
            accent5: "5B6B73", accent6: "B7C2C7", hlink: HEX.teal, folHlink: "5B6B73" },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "NIDS on a CPU: results";
const C = pres.SchemeColor;
const W = 13.33;

pres.defineSlideMaster({
  title: "Title dark", background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.1, w: 11.7, h: 1.8, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 11.7, h: 1.2, fontSize: 20, color: C.accent6, valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Title only", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.45, w: 12.1, h: 0.8, fontSize: 28, bold: true, color: C.text1, valign: "middle", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent3 },
});

const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelColor: HEX.slate, valAxisLabelColor: HEX.grey,
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 11, dataLabelColor: HEX.slate, legendFontSize: 12 };
const grid = () => ({ color: "DDE3E6", size: 0.5 });

function note(s, text, y = 6.85) {
  s.addText(text, { x: 0.6, y, w: 11.5, h: 0.35, fontSize: 11, color: C.accent3, isTextBox: true, margin: 0 });
}
function card(s, x, y, w, h, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 }, line: { type: "none" }, objectName: name });
}
function stat(s, x, y, w, big, label, color) {
  s.addText(big, { x, y, w, h: 1.0, fontSize: 54, bold: true, fontFace: "Cambria", color, isTextBox: true, margin: 0 });
  s.addText(label, { x, y: y + 1.05, w, h: 0.9, fontSize: 15, color: C.text2, isTextBox: true, margin: 0, valign: "top" });
}

// 1. Title
pres.addSection({ title: "Overview" });
let s = pres.addSlide({ masterName: "Title dark", sectionTitle: "Overview" });
s.addText("Detecting network attacks on a laptop CPU", { placeholder: "title" });
s.addText("Mamba, Transformer and graph classifiers with GAN class balancing on NF-ToN-IoT-v2 · Data Security project, December 2026", { placeholder: "body" });
s.addNotes("Version 2 of the project: supervised attack classification, comparing the model families the course asked for, all trained on a laptop CPU.");

// 2. Main message
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Overview" });
s.addText("Context wins, Mamba ties the Transformer, the GAN adds little", { placeholder: "title" });
const stats = [
  ["0.839", "Time-Series Mamba + GAN, mean macro-F1 over 3 seeds", C.accent1],
  ["0.832", "Transformer, no balancing; trains about 9× faster", C.accent2],
  ["+0.009", "Largest GAN gain on any model, inside the seed spread", C.text2],
  ["0.77", "Per-flow MLP with no context: the baseline every model beats", C.accent3],
];
stats.forEach(([b, l, c], i) => { card(s, 0.6 + i * 3.1, 1.7, 2.85, 3.0, `stat-card-${i}`); stat(s, 0.85 + i * 3.1, 2.0, 2.4, b, l, c); });
s.addText([
  { text: "Six models, two balancing arms, three seeds each: 36 runs on the same 55,000 test flows.", options: { breakLine: true } },
  { text: "Every score is test macro-F1 over the ten traffic classes." },
], { x: 0.6, y: 5.1, w: 12.1, h: 1.0, fontSize: 16, color: C.text2, isTextBox: true, margin: 0, paraSpaceAfter: 6 });
s.addNotes("The headline: models that see context beat the per-flow MLP. Mamba with GAN and the Transformer are statistically tied; the Transformer is far cheaper. GAN balancing gives no gain larger than seed noise.");

// 3. The task
pres.addSection({ title: "Setup" });
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Setup" });
s.addText("The brief: five model families and a GAN, all on a CPU", { placeholder: "title" });
const asks = [
  ["Time-Series Mamba", "Selective state-space scan written in plain PyTorch, no CUDA kernels"],
  ["Vision Mamba", "The flow window treated as a 16 × 28 image, cut into patches"],
  ["Transformer", "2 layers, 4 heads, the attention baseline for Mamba"],
  ["Graph neural network", "E-GraphSAGE: IP addresses are nodes, flows are edges"],
  ["GAN for class imbalance", "Conditional WGAN-GP tops up the four rarest attack classes"],
];
asks.forEach(([h, d], i) => {
  const y = 1.65 + i * 1.0;
  s.addShape(pres.shapes.OVAL, { x: 0.7, y: y + 0.08, w: 0.55, h: 0.55, fill: { color: i === 4 ? C.accent1 : C.accent2 }, line: { type: "none" }, objectName: `ask-dot-${i}` });
  s.addText(String(i + 1), { x: 0.7, y: y + 0.08, w: 0.55, h: 0.55, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", isTextBox: true, margin: 0 });
  s.addText(h, { x: 1.5, y, w: 3.6, h: 0.7, fontSize: 18, bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
  s.addText(d, { x: 5.2, y, w: 7.5, h: 0.7, fontSize: 16, color: C.text2, valign: "middle", isTextBox: true, margin: 0 });
});
s.addText("Plus a TCN (the encoder from version 1) and a per-flow MLP as baselines.", { x: 0.7, y: 6.6, w: 12, h: 0.4, fontSize: 14, italic: true, color: C.accent3, isTextBox: true, margin: 0 });
s.addNotes("These are the five items asked for. I chose supervised classification with GAN balancing (option B).");

// 4. Data
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Setup" });
s.addText("Ten classes, and four of them are rare", { placeholder: "title" });
const cls = ["Benign", "ddos", "xss", "password", "scanning", "dos", "injection", "backdoor", "ransomware", "mitm"];
const trainFlows = [78803, 57050, 39129, 36198, 23699, 22017, 15268, 4643, 2374, 819];
s.addChart(pres.charts.BAR, [{ name: "Training flows", labels: cls, values: trainFlows }], {
  x: 0.5, y: 1.4, w: 7.6, h: 5.3, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [HEX.grey, HEX.grey, HEX.grey, HEX.grey, HEX.grey, HEX.grey, HEX.amber, HEX.amber, HEX.amber, HEX.amber],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0", valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
  showLegend: false, showTitle: true, title: "Real training flows per class (amber = topped up by the GAN)", titleFontSize: 13, titleColor: HEX.slate, ...chartText,
});
card(s, 8.5, 1.6, 4.25, 4.9, "data-card");
s.addText([
  { text: "NF-ToN-IoT-v2 NetFlow records", options: { bold: true, breakLine: true } },
  { text: "78 slices of 5,000 consecutive flows", options: { bullet: true, breakLine: true } },
  { text: "Whole slices split 56 train / 11 val / 11 test", options: { bullet: true, breakLine: true } },
  { text: "28 flow features, log-scaled, scaler fitted on train only", options: { bullet: true, breakLine: true } },
  { text: "Rare classes topped up to 20,000 training flows with synthetic ones", options: { bullet: true, breakLine: true } },
  { text: "Validation and test stay 100% real", options: { bullet: true } },
], { x: 8.8, y: 1.85, w: 3.7, h: 4.5, fontSize: 15, color: C.text1, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 8 });
s.addNotes("mitm has only 819 training flows and 15 test flows; that matters later.");

// 5. Four views
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Setup" });
s.addText("Four views of the same flows", { placeholder: "title" });
const views = [
  ["Flow", "MLP", "One flow on its own: no context"],
  ["Sequence", "Mamba · Transformer · TCN", "The host's last 16 flows as a time series"],
  ["Image", "Vision Mamba", "The 16-flow window as a 16 × 28 grid of 1 × 14 patches"],
  ["Graph", "E-GraphSAGE", "One graph per slice; each flow is an edge between IPs"],
];
views.forEach(([v, m, d], i) => {
  const x = 0.6 + i * 3.1;
  card(s, x, 1.7, 2.85, 4.4, `view-card-${i}`);
  s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 2.0, w: 0.8, h: 0.8, fill: { color: i === 0 ? C.accent3 : C.accent2 }, line: { type: "none" }, objectName: `view-dot-${i}` });
  s.addText(String(i + 1), { x: x + 0.3, y: 2.0, w: 0.8, h: 0.8, fontSize: 22, bold: true, color: C.background1, align: "center", valign: "middle", isTextBox: true, margin: 0 });
  s.addText(v, { x: x + 0.3, y: 3.05, w: 2.3, h: 0.5, fontSize: 22, bold: true, fontFace: "Cambria", color: C.text1, isTextBox: true, margin: 0 });
  s.addText(m, { x: x + 0.3, y: 3.6, w: 2.3, h: 0.7, fontSize: 15, bold: true, color: C.accent1, valign: "top", isTextBox: true, margin: 0 });
  s.addText(d, { x: x + 0.3, y: 4.4, w: 2.3, h: 1.5, fontSize: 15, color: C.text2, valign: "top", isTextBox: true, margin: 0 });
});
s.addText("Same flows, same optimiser, same best-epoch selection on validation macro-F1 for every model.", { x: 0.6, y: 6.4, w: 12, h: 0.4, fontSize: 14, italic: true, color: C.accent3, isTextBox: true, margin: 0 });

// 6. Results
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Results" });
s.addText("Context beats single flows; the GAN barely moves any model", { placeholder: "title" });
const models = ["Time-Series Mamba", "Transformer", "Vision Mamba", "GNN", "TCN", "MLP"];
s.addChart(pres.charts.BAR, [
  { name: "No balancing", labels: models, values: [0.832, 0.832, 0.817, 0.811, 0.803, 0.771] },
  { name: "With GAN flows", labels: models, values: [0.839, 0.831, 0.826, 0.806, 0.811, 0.771] },
], {
  x: 0.5, y: 1.45, w: 8.4, h: 5.3, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.grey, HEX.amber],
  valAxisMinVal: 0.7, valAxisMaxVal: 0.86, valAxisMajorUnit: 0.04, valAxisLabelFormatCode: "0.00", valGridLine: grid(), catGridLine: { style: "none" },
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 10,
  showLegend: true, legendPos: "t", showTitle: false, ...chartText,
});
card(s, 9.2, 1.6, 3.55, 4.9, "results-card");
s.addText([
  { text: "Seed spread is larger than the GAN effect", options: { bold: true, breakLine: true } },
  { text: "Mean of 3 seeds. Standard deviations run 0.013 to 0.044.", options: { breakLine: true } },
  { text: "Biggest GAN gain: +0.009 (Vision Mamba and TCN).", options: { breakLine: true } },
  { text: "Axis starts at 0.70 to show the small gaps.", options: { italic: true, color: HEX.grey } },
], { x: 9.45, y: 1.85, w: 3.1, h: 4.5, fontSize: 15, color: C.text1, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 10 });
note(s, "Source: results/supervised/summary_seeds.csv · test macro-F1, seeds 11, 12, 13");
s.addNotes("Read across: context models 0.80 to 0.84, MLP 0.77. Read within each pair: GAN changes are tiny compared with the seed-to-seed spread.");

// 7. Mamba vs Transformer
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Results" });
s.addText("Mamba matches the Transformer at 3 to 9 times the CPU cost", { placeholder: "title" });
card(s, 0.6, 1.6, 5.4, 4.9, "tie-card");
s.addText("Accuracy: a tie", { x: 0.9, y: 1.85, w: 4.8, h: 0.5, fontSize: 20, bold: true, color: C.text1, isTextBox: true, margin: 0 });
[["Mamba + GAN", "0.839 ± 0.023", HEX.amber], ["Transformer", "0.832 ± 0.014", HEX.teal], ["Mamba, no GAN", "0.832 ± 0.013", HEX.slate]].forEach(([m, v, c], i) => {
  s.addText(m, { x: 0.9, y: 2.5 + i * 0.55, w: 2.4, h: 0.5, fontSize: 20, bold: true, color: c, isTextBox: true, margin: 0 });
  s.addText(v, { x: 3.3, y: 2.5 + i * 0.55, w: 2.4, h: 0.5, fontSize: 20, bold: true, color: c, isTextBox: true, margin: 0 });
});
s.addText("The gap is a third of one standard deviation. The Transformer also has the fewest benign false alarms (2.1%).", { x: 0.9, y: 4.4, w: 4.8, h: 1.8, fontSize: 15, color: C.text2, valign: "top", isTextBox: true, margin: 0 });
s.addChart(pres.charts.BAR, [{ name: "Minutes per training run", labels: ["Transformer", "Transformer + GAN", "Mamba", "Mamba + GAN", "Vision Mamba", "Vision Mamba + GAN"], values: [4, 7, 13, 35, 51, 117] }], {
  x: 6.4, y: 1.5, w: 6.4, h: 5.1, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [HEX.teal, HEX.teal, HEX.amber, HEX.amber, HEX.grey, HEX.grey],
  showValue: true, dataLabelPosition: "outEnd", valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
  showTitle: true, title: "Minutes per training run on the laptop CPU (seed 11)", titleFontSize: 13, titleColor: HEX.slate, ...chartText,
});
s.addNotes("Mamba's linear-time advantage needs a fused GPU scan kernel. In plain PyTorch on a CPU, attention over 16-flow windows is cheaper.");

// 8. GAN balancing
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Results" });
s.addText("GAN balancing gives no reliable gain and hurts the GNN", { placeholder: "title" });
const cols = [
  ["No gain", C.accent3, "Across all six models the GAN changes mean macro-F1 by −0.005 to +0.009, always inside the seed spread."],
  ["Hurts the GNN", C.accent4, "Rare-class recall drops from 0.71 to 0.63 and benign false alarms rise from 5.9% to 10.9%. Synthetic edges distort the graph."],
  ["Simpler fixes are worse", C.accent3, "On the MLP, class weights (0.727) and SMOTE (0.733) both score below no balancing (0.771)."],
];
cols.forEach(([h, c, d], i) => {
  const x = 0.6 + i * 4.15;
  card(s, x, 1.7, 3.9, 3.0, `gan-card-${i}`);
  s.addText(h, { x: x + 0.3, y: 1.95, w: 3.3, h: 0.6, fontSize: 22, bold: true, fontFace: "Cambria", color: c, isTextBox: true, margin: 0 });
  s.addText(d, { x: x + 0.3, y: 2.75, w: 3.3, h: 1.8, fontSize: 16, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
});
s.addText("Rare-class recall sits near 0.71 for every model because mitm is never detected (next slides).", { x: 0.6, y: 5.0, w: 12, h: 0.4, fontSize: 14, italic: true, color: C.accent3, isTextBox: true, margin: 0 });

// 9. Synthetic data quality
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Results" });
s.addText("GAN flows are unrealistic; SMOTE flows are mostly copies", { placeholder: "title" });
const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.slate } } });
const rows = [
  [hdr("Check"), hdr("GAN"), hdr("SMOTE"), hdr("What it means")],
  ["Real-vs-synthetic detector AUROC", "1.00", "0.57", "0.5 = cannot tell them apart"],
  ["Train on synthetic, test on real (macro-F1)", "0.752", "0.820", "usefulness for a classifier"],
  ["Train on real, test on real (same check)", "0.820", "0.786", "reference for the row above"],
  ["Median distance to nearest real flow", "1.03", "0.00", "real validation flows: 0.15 to 0.19"],
  ["Exact copies of a real training flow", "0%", "59%", "memorisation"],
];
s.addTable(rows, { x: 0.6, y: 1.7, w: 12.1, colW: [4.4, 1.6, 1.6, 4.5], fontSize: 15, color: HEX.ink, border: { type: "solid", color: "DDE3E6", pt: 1 }, rowH: 0.62, valign: "middle", fill: { color: HEX.white } });
s.addText("Neither kind of synthetic flow adds information the models do not already have, which fits the flat GAN results.", { x: 0.6, y: 5.75, w: 12.1, h: 0.6, fontSize: 16, color: C.text2, isTextBox: true, margin: 0 });
note(s, "Source: results/supervised/synth_quality.json · gradient-boosted checks on the four topped-up classes, 2,000 flows per class");

// 10. Per-class
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Results" });
s.addText("Context helps most on xss and injection; mitm is never caught", { placeholder: "title" });
const pc = ["Benign", "scanning", "password", "injection", "ddos", "dos", "xss", "backdoor", "ransomware", "mitm"];
s.addChart(pres.charts.BAR, [
  { name: "MLP (one flow)", labels: pc, values: [0.966, 0.940, 0.989, 0.773, 0.930, 0.883, 0.745, 0.995, 0.949, 0] },
  { name: "Transformer (16-flow window)", labels: pc, values: [0.978, 0.933, 0.939, 0.890, 0.932, 0.954, 0.973, 0.996, 0.958, 0] },
], {
  x: 0.5, y: 1.45, w: 8.6, h: 5.3, barDir: "col", barGapWidthPct: 50, chartColors: [HEX.grey, HEX.teal],
  valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00", valGridLine: grid(), catGridLine: { style: "none" },
  showLegend: true, legendPos: "t", showTitle: false, ...chartText,
});
card(s, 9.4, 1.6, 3.35, 4.9, "mitm-card");
s.addText([
  { text: "xss: 0.75 → 0.97", options: { bold: true, color: HEX.teal, breakLine: true } },
  { text: "injection: 0.77 → 0.89", options: { bold: true, color: HEX.teal, breakLine: true } },
  { text: "One flow looks benign; a run of them does not.", options: { breakLine: true } },
  { text: "mitm: 0 everywhere", options: { bold: true, color: HEX.red, breakLine: true } },
  { text: "Only 15 mitm flows in the test slices, so it cannot be evaluated." },
], { x: 9.65, y: 1.85, w: 2.9, h: 4.5, fontSize: 15, color: C.text1, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 10 });
note(s, "Recall per class on the test slices, seed 11");

// 11. CPU benchmark
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Results" });
s.addText("On a CPU, attention is cheaper than a pure-PyTorch Mamba scan", { placeholder: "title" });
const L = ["16", "32", "64", "128", "256", "512"];
s.addChart(pres.charts.LINE, [
  { name: "Transformer", labels: L, values: [3.3, 1.4, 1.8, 1.0, 1.3, 1.9] },
  { name: "Mamba, sequential scan", labels: L, values: [11.8, 16.6, 20.0, 30.1, 52.1, 101.8] },
  { name: "Mamba, parallel scan", labels: L, values: [13.8, 10.9, 11.9, 12.1, 17.1, null] },
], {
  x: 0.5, y: 1.45, w: 8.6, h: 5.2, chartColors: [HEX.teal, HEX.amber, HEX.grey], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7,
  valGridLine: grid(), catGridLine: { style: "none" }, showLegend: true, legendPos: "t",
  showCatAxisTitle: true, catAxisTitle: "Window length (flows)", catAxisTitleFontSize: 12, catAxisTitleColor: HEX.slate,
  showValAxisTitle: true, valAxisTitle: "Minutes per epoch (500,000 flows)", valAxisTitleFontSize: 12, valAxisTitleColor: HEX.slate, ...chartText,
});
card(s, 9.4, 1.6, 3.35, 4.9, "cpu-card");
s.addText([
  { text: "Why windows are 16 flows", options: { bold: true, breakLine: true } },
  { text: "Mamba's linear-time edge needs a fused GPU kernel.", options: { breakLine: true } },
  { text: "The parallel scan runs out of memory at 512 flows (9.5 GB at 256).", options: { breakLine: true } },
  { text: "Window models get 4 epochs because of this cost." },
], { x: 9.65, y: 1.85, w: 2.9, h: 4.5, fontSize: 15, color: C.text1, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 10 });
note(s, "Source: scripts/bench_cpu.py · results/cpu_benchmark*.csv");

// 11b. Later traffic
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Results" });
s.addText("On later traffic, every model loses about half its macro-F1", { placeholder: "title" });
const tm = ["Transformer", "GNN", "TCN", "MLP"];
s.addChart(pres.charts.BAR, [
  { name: "Random split", labels: tm, values: [0.836, 0.761, 0.800, 0.763] },
  { name: "Time-ordered split (later traffic)", labels: tm, values: [0.379, 0.397, 0.375, 0.360] },
], {
  x: 0.5, y: 1.45, w: 8.4, h: 5.3, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.grey, HEX.red],
  valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00", valGridLine: grid(), catGridLine: { style: "none" },
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 10,
  showLegend: true, legendPos: "t", showTitle: false, ...chartText,
});
card(s, 9.2, 1.6, 3.55, 4.9, "time-card");
s.addText([
  { text: "Detection holds, naming fails", options: { bold: true, breakLine: true } },
  { text: "79% to 92% of later attacks are still flagged as attacks.", options: { breakLine: true } },
  { text: "Most later dos and mitm flows are labelled benign.", options: { breakLine: true } },
  { text: "Context models no longer beat the MLP.", options: { breakLine: true } },
  { text: "Within each attack group: earliest 70% of slices train, latest 15% test.", options: { italic: true, color: HEX.grey } },
], { x: 9.45, y: 1.85, w: 3.1, h: 4.5, fontSize: 15, color: C.text1, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 10 });
note(s, "Source: results/supervised_time/summary.csv · no balancing, seed 11, one run each");
s.addNotes("Random-split scores overstate deployed performance. Later dos looks different enough that 58% is called benign by the Transformer. Matches the drift seen in version 1.");

// 12. Limitations and next steps
pres.addSection({ title: "Close" });
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Close" });
s.addText("Limitations and next steps", { placeholder: "title" });
card(s, 0.6, 1.6, 5.9, 3.6, "limits-card");
s.addText("Limitations", { x: 0.9, y: 1.85, w: 5.3, h: 0.5, fontSize: 20, bold: true, color: C.accent4, isTextBox: true, margin: 0 });
s.addText([
  { text: "One dataset; later traffic drops macro-F1 to about 0.4", options: { bullet: true, breakLine: true } },
  { text: "No timestamps: row order stands in for time", options: { bullet: true, breakLine: true } },
  { text: "4 epochs for window models may understate Mamba", options: { bullet: true, breakLine: true } },
  { text: "mitm cannot be evaluated (15 test flows)", options: { bullet: true, breakLine: true } },
  { text: "Fusion (0.865) picked its members on test scores", options: { bullet: true } },
], { x: 0.9, y: 2.5, w: 5.3, h: 3.8, fontSize: 16, color: C.text1, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 8 });
card(s, 6.85, 1.6, 5.9, 3.6, "next-card");
s.addText("Next steps", { x: 7.15, y: 1.85, w: 5.3, h: 0.5, fontSize: 20, bold: true, color: C.accent2, isTextBox: true, margin: 0 });
s.addText([
  { text: "Handle drift: retrain on recent traffic and track per-class recall over time", options: { bullet: true, breakLine: true } },
  { text: "Cross-dataset check on NF-UNSW-NB15-v2 (attack vs benign)", options: { bullet: true, breakLine: true } },
  { text: "For a CPU deployment, use the Transformer: same accuracy, a ninth of the cost", options: { bullet: true } },
], { x: 7.15, y: 2.5, w: 5.3, h: 3.8, fontSize: 16, color: C.text1, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 8 });

// 13. Close
s = pres.addSlide({ masterName: "Title dark", sectionTitle: "Close" });
s.addText("Context matters more than the architecture or the balancing", { placeholder: "title" });
s.addText("Code, results and the full report: the project repository (v2 on main, v1 under the tag v1-tcn-evt)", { placeholder: "body" });

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
