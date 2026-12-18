"use strict";

// Manuscript Fig. 1, stimulus 8a91000e. Each pair is [observer counts, GPT-6.2 Astra counts].
// The scenario and movement wording come from data/stimuli.csv and data/descriptions/motion.csv.
const labels = ["Anger", "Contempt", "Disgust", "Fear", "Gratitude", "Guilt",
                "Jealousy", "Joy", "Pride", "Sadness", "Shame", "Surprise"];
const counts = {
  V:  [[2, 0, 2, 0, 0, 8, 1, 0, 0, 22, 1, 0], [1, 0, 0, 2, 0, 6, 0, 0, 0, 19, 7, 1]],
  D:  [[1, 0, 7, 4, 0, 8, 0, 0, 0, 14, 1, 1], [2, 0, 1, 5, 0, 4, 0, 0, 0, 15, 5, 4]],
  S:  [[1, 0, 2, 0, 1, 0, 0, 24, 1, 1, 0, 6], [1, 0, 0, 1, 0, 0, 0, 24, 3, 2, 0, 5]],
  SV: [[2, 1, 1, 0, 0, 0, 0, 0, 0, 32, 0, 0], [4, 0, 1, 1, 0, 0, 0, 0, 0, 25, 2, 3]],
  SD: [[3, 2, 4, 0, 0, 0, 0, 7, 0, 17, 0, 3], [4, 0, 2, 1, 0, 0, 0, 0, 0, 20, 0, 9]]
};
const scenario = "“Watch a baseball game.”";
const description = "“The person puts his hands in front of his body, then holds his head with both hands, squats down, and shakes his head.”";
const takeaways = {
  V: "Sadness led both distributions, with 22 votes from viewers and 19 in the forecast. Only one viewer chose shame, but the model predicted seven.",
  D: "The forecast was close on sadness (15 versus 14). It assigned one vote to disgust, which seven readers chose.",
  S: "The scenario left the outcome open. Both the readers and the model assigned 24 votes to joy, even though the actor was asked to express sadness.",
  SV: "With the scenario, 32 viewers chose sadness. The model predicted 25, assigning four votes to anger and three to surprise.",
  SD: "Seven readers chose joy, yet the model gave it zero votes. Both distributions still put sadness first."
};

const one = (selector, parent = document) => parent.querySelector(selector);
const all = (selector, parent = document) => [...parent.querySelectorAll(selector)];
const steps = all(".steps button");
const video = one("video");
const play = one(".play");
const demo = one("#demonstration");
// The video is the study stimulus. Only the playback button changes this preference.
let wantsMotion = true;
let selected = null;

function selectButton(buttons, active) {
  buttons.forEach((button, i) => button.setAttribute("aria-pressed", i === active));
}

const choices = labels.map((label, i) => {
  const button = document.createElement("button");
  button.textContent = label;
  button.setAttribute("aria-pressed", false);
  button.addEventListener("click", () => {
    selected = i;
    selectButton(choices, selected);
    one("#response").textContent = "You chose " + label.toLowerCase() + ".";
  });
  one("#choices").append(button);
  return button;
});

one(".prediction").innerHTML = labels.map((label, i) => {
  const n = counts.V[1][i];
  return `<div><dt>${label}</dt><dd style="--length:${n / 36 * 100}%">${n}</dd></div>`;
}).join("");

// Base-2 JSD for one full group and one forecast. Both rows have 36 votes.
function divergence(a, b) {
  const term = (x, y) => x ? (x / 36) * Math.log2(2 * x / (x + y)) : 0;
  return a.reduce((sum, x, i) => sum + (term(x, b[i]) + term(b[i], x)) / 2, 0);
}

function compare(key) {
  const [people, model] = counts[key];
  one("#pairs").innerHTML = labels.map((label, i) =>
    `<div class="pair">
      <span>${people[i]}<i style="--count:${people[i]}"></i></span>
      <b class="${key === "V" && selected === i ? "chosen" : ""}">${label}</b>
      <span>${model[i]}<i style="--count:${model[i]}"></i></span>
    </div>`).join("");
  const pick = one(".pick");
  pick.hidden = key !== "V" || selected === null;
  pick.textContent = "";
  if (!pick.hidden) {
    const n = people[selected];
    pick.textContent = "Your choice was " + labels[selected].toLowerCase() +
      ". " + n + " of 36 viewers chose it.";
  }
  const evidence = [];
  if (key.includes("S")) evidence.push(scenario);
  if (key.includes("D")) evidence.push(description);
  if (key.includes("V")) evidence.push("Viewers saw continuous motion. The model received ordered frames.");
  one("#evidence").textContent = evidence.join(" ");
  one("#difference").textContent = takeaways[key];
  one("#distance").textContent = "Full-group JSD is " + divergence(people, model).toFixed(3) +
    ". Zero means an exact match.";
}

// The single trial and the study results remember their conditions independently.
function conditionPicker(root, initial, render) {
  const contexts = all("[data-context]", root);
  const formats = all("[data-format]", root);
  let key = initial;
  let lastFormat = "V";

  function show(next = key) {
    key = next;
    const context = key.startsWith("S") ? "S" : "";
    const format = key.slice(context.length);
    if (format) lastFormat = format;
    selectButton(contexts, contexts.findIndex(b => b.dataset.context === context));
    selectButton(formats, formats.findIndex(b => b.dataset.format === format));
    render(key);
  }

  for (const group of [contexts, formats]) {
    group.forEach((button, i) => {
      button.addEventListener("click", () => {
        const {context, format} = button.dataset;
        // Leaving scenario only restores the previous movement format.
        if (context === "") show(lastFormat);
        else if (context === "S") show(key === "S" ? "S" : "S" + lastFormat);
        else if (format === "") show("S");
        else show((key.startsWith("S") ? "S" : "") + format);
      });
      button.addEventListener("keydown", event => {
        const delta = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -1, ArrowDown: 1}[event.key];
        if (!delta) return;
        event.preventDefault();
        const next = group[(i + delta + group.length) % group.length];
        next.focus();
        next.click();
      });
    });
  }
  return show;
}

const showExample = conditionPicker(one("#counts"), "V", compare);

// Both steps share the same muted loop, so switching explanations never reloads the clip.
function playbackLabel() {
  play.textContent = video.paused ? "Play motion" : "Pause motion";
}

function syncPlayback() {
  if (!video.src || video.error) return;
  if (demo.hidden || document.hidden || !wantsMotion) {
    video.pause();
  } else if (video.paused) {
    // A blocked autoplay attempt leaves the same button available for manual playback.
    video.play().catch(playbackLabel);
  }
  playbackLabel();
}

play.addEventListener("click", () => {
  wantsMotion = video.paused;
  syncPlayback();
});
video.addEventListener("play", playbackLabel);
video.addEventListener("pause", playbackLabel);
video.addEventListener("error", () => {
  video.hidden = play.hidden = true;
  one("#unavailable").hidden = false;
});
document.addEventListener("visibilitychange", syncPlayback);

function showStep(index) {
  selectButton(steps, index);
  demo.hidden = index === 2;
  one("#trial").hidden = index !== 0;
  one("#forecast").hidden = index !== 1;
  one("#counts").hidden = index !== 2;
  if (index === 2) showExample();
  syncPlayback();
  steps[index].focus({preventScroll: true});
  const experiment = one("#experiment");
  if (experiment.getBoundingClientRect().top < 0) experiment.scrollIntoView();
}

steps.forEach((button, i) => button.addEventListener("click", () => showStep(i)));
one("#see-forecast").addEventListener("click", () => showStep(1));
one("#see-counts").addEventListener("click", () => showStep(2));

// Some static servers ignore byte ranges. A local Blob lets the small clip seek reliably.
async function loadClip() {
  let url = video.dataset.src;
  if (location.protocol !== "file:") {
    try {
      const response = await fetch(url);
      if (response.ok) url = URL.createObjectURL(await response.blob());
    } catch {
      // Let the media element try the relative URL and handle any playback error.
    }
  }
  video.muted = true;
  video.src = url;
  syncPlayback();
}
loadClip();

// Fig. 2a, fig2_observed.csv. Human accuracy pools all available judgments.
const humanAccuracy = {
  D: 100 * 1580 / 6480, SD: 100 * 1816 / 6480,
  V: 100 * 2197 / 6480, SV: 100 * 2571 / 6480, S: 100 * 1294 / 6479
};

// Per model and condition, in order:
// Fig. 6, fig6_vote_by_model.csv: intended and human_vote (%), fractional credit for ties.
// Fig. 3, fig3.csv: mean JSD against held-out halves, in the same condition.
const modelResults = {
  "GPT-5.5": {
    S: [21.66666667, 56.57407407, 0.2207605680918009],
    D: [33.88888889, 58.10185185, 0.2162426224695036],
    SD: [39.16666667, 52.22222222, 0.2458218404087462]
  },
  "GPT-6.2 Astra": {
    S: [21.57407407, 58.24074074, 0.2098899697499376],
    D: [35.55555556, 57.63888889, 0.2082278779083914],
    V: [22.5, 38.61111111, 0.3307279832477213],
    SD: [39.16666667, 55.55555556, 0.2453921629903127],
    SV: [36.11111111, 47.87037037, 0.2932691975619798]
  },
  "Gemini 3.8 Flash": {
    S: [24.72222222, 64.44444444, 0.199888621020619],
    D: [34.72222222, 57.36111111, 0.2217085911602081],
    V: [25, 42.5, 0.3589050509310797],
    SD: [40.27777778, 51.11111111, 0.2503017457651357],
    SV: [40.27777778, 51.48148148, 0.3250229357106059]
  },
  "Gemini 4 Neon": {
    S: [22.5, 62.5, 0.194456634656705],
    D: [35.18518519, 62.5462963, 0.2078526605703007],
    V: [25, 44.16666667, 0.3166153315676017],
    SD: [43.61111111, 53.05555556, 0.2283617215653757],
    SV: [37.77777778, 49.81481481, 0.2840154588852644]
  },
  "GPT-OSS 120B": {
    S: [19.53703704, 48.7962963, 0.2986417401545632],
    D: [33.61111111, 47.26851852, 0.2816177464693151],
    SD: [33.7962963, 49.35185185, 0.2976822539208307]
  },
  "GPT-OSS 20B": {
    S: [18.51851852, 54.53703704, 0.3069759781910082],
    D: [31.66666667, 49.02777778, 0.2785430217254323],
    SD: [33.24074074, 47.40740741, 0.3184904822021431]
  },
  "Muse-Glimmer 30B": {
    S: [22.91666667, 44.21296296, 0.3186298833859546],
    D: [34.49074074, 43.7962963, 0.2806034094001327],
    V: [15.55555556, 16.38888889, 0.4556350581569294],
    SD: [39.16666667, 42.36111111, 0.3163127091852549],
    SV: [25.55555556, 28.14814815, 0.4391724220586526]
  },
  "GLM-4.7 Flash": {
    S: [21.06481481, 49.13888889, 0.3044861264113291],
    D: [29.44444444, 40.74074074, 0.3141993987925001],
    SD: [35.83333333, 39.44444444, 0.3335925907165913]
  },
  "Gemma 4 31B": {
    S: [23.05555556, 55.83333333, 0.2359257125101538],
    D: [33.61111111, 51.25, 0.2603494257341902],
    V: [21.85185185, 24.53703704, 0.4990113245576544],
    SD: [36.11111111, 49.72222222, 0.2955883754092023],
    SV: [31.38888889, 39.39814815, 0.4301400319244259]
  },
  "Gemma 3 27B": {
    S: [13.61111111, 33.51851852, 0.3446935605162052],
    D: [27.77777778, 44.02777778, 0.278157442773505],
    SD: [26.66666667, 39.02777778, 0.3129513327598439]
  },
  "Qwen 3.8 27B": {
    S: [16.66666667, 39.16666667, 0.4156342304138555],
    D: [29.72222222, 44.86111111, 0.3236869977712747],
    SD: [29.44444444, 50, 0.3310072673045284]
  },
  "Qwen 4": {
    S: [13.24074074, 30.87962963, 0.3575725863190587],
    D: [27.22222222, 42.08333333, 0.3192107595949252],
    SD: [27.77777778, 41.66666667, 0.3355163241112626]
  }
};
const conditions = {
  D: "Description",
  SD: "Scenario + description",
  V: "Animation",
  SV: "Scenario + animation",
  S: "Scenario only"
};
const keys = Object.keys(conditions);
const models = Object.keys(modelResults);
const complete = models.filter(name => keys.every(key => modelResults[name][key]));
const modelOrder = [...complete, ...models.filter(name => !complete.includes(name))];

// Base-2 divergence with equal weights is bounded by 1. Convert before rounding.
function modelMeasure(name, key, i) {
  const row = modelResults[name][key];
  if (!row) return;
  return i === 3 ? 1 - row[2] : row[i - 1];
}

const averages = {};
for (const key of keys) {
  const means = [1, 2, 3].map(i =>
    complete.reduce((sum, name) => sum + modelMeasure(name, key, i), 0) / complete.length);
  averages[key] = [humanAccuracy[key], ...means];
}

function formatMeasure(value, i) {
  if (value === undefined) return "N/A";
  return i === 3 ? value.toFixed(3) : value.toFixed(2) + "%";
}

// Share labels and numeric formatting between the chart and its complete data table.
const measures = all(".rates dt");
const table = one("#results-table");
for (const [i, measure] of measures.entries()) {
  const body = table.createTBody();
  const group = "measure-" + i;
  const head = body.insertRow();
  head.innerHTML = `<th scope="rowgroup" id="${group}">${measure.innerHTML}</th>` +
    keys.map(key => `<th scope="col" id="${group}-${key}" data-key="${key}">${conditions[key].replace("+ ", "+ <br>")}</th>`).join("");

  function addRow(name, valueFor) {
    const row = body.insertRow();
    const id = group + "-" + row.sectionRowIndex;
    row.innerHTML = `<th scope="row" id="${id}">${name}</th>` + keys.map(key =>
      `<td data-key="${key}" headers="${group} ${group}-${key} ${id}">${formatMeasure(valueFor(key), i)}</td>`
    ).join("");
    return row;
  }

  if (i === 0) {
    addRow("Observers", key => humanAccuracy[key]);
  } else {
    addRow("Five-model mean", key => averages[key][i]).className = "model-mean";
    for (const name of modelOrder) {
      const row = addRow(name, key => modelMeasure(name, key, i));
      if (!complete.includes(name)) row.className = "text-only";
    }
  }
}

const bars = all(".rate-bar");
const scales = [100, 100, 100, 1];
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let displayed;
let currentCondition;
let animationFrame;

function drawRates(values) {
  displayed = values;
  bars.forEach((bar, i) => {
    bar.style.width = values[i] / scales[i] * 100 + "%";
    bar.firstElementChild.textContent = formatMeasure(values[i], i);
  });
}

function showRates(key) {
  if (key === currentCondition) return;
  currentCondition = key;
  const target = averages[key];
  one("#rates-status").textContent = conditions[key] + ". " + measures.map((dt, i) =>
    dt.textContent + ", " + formatMeasure(target[i], i)
  ).join(". ");

  // Start at the visible lengths, including when a click interrupts an earlier change.
  if (!displayed) return drawRates(target);
  cancelAnimationFrame(animationFrame);
  const from = displayed;
  const start = performance.now();
  const duration = reducedMotion.matches ? 320 : 620;
  function update(now) {
    const t = Math.max(0, (now - start) / duration);
    if (t >= 1) return drawRates(target);
    const progress = t * t * (3 - 2 * t);
    drawRates(from.map((value, i) => value + (target[i] - value) * progress));
    animationFrame = requestAnimationFrame(update);
  }
  animationFrame = requestAnimationFrame(update);
}

const chooseResults = conditionPicker(one("#label-chart"), "D", showRates);
chooseResults();

// Fig. 7 uses a fixed model weight of three raters, for each of four group sizes.
const sizes = all(".gains button");
sizes.forEach((button, i) => button.addEventListener("click", () => {
  selectButton(sizes, i);
  const n = [3, 6, 12, 18][i];
  const share = 300 / (n + 3);
  one("#panel").textContent = n + " observers";
  one("#share").textContent = Number(share.toFixed(1)) + "% forecast";
  one(".ratio").style.setProperty("--split", (100 - share) + "%");
}));
