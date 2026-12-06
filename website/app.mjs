const $ = id => document.getElementById(id);
const article = $("article"), status = $("status"), method = $("method");
let worker, busy = false, sampleIndex = 0, experiment;

const samples = [
  "A city library has opened a new reading room after a six-month renovation. The reading room seats forty people and will host free evening classes for adults. Staff said the classes were designed for residents who cannot visit the library during working hours. Volunteers helped move the collection while builders installed lighting and repaired the windows. Registration for the first evening class opens on Monday.",
  "A coastal research team has started tracking water temperatures in three local bays. The team placed sensors below the surface to record temperatures throughout the summer. Volunteers will collect sensor readings every two weeks. Researchers hope the temperature records will help explain changes in the timing of fish migrations. The team plans to publish the readings after the season ends."
];
const stop = new Set(("a an the and or for but so in on at to from by of as is are was were will has have had be been it its he she they their his her that this these those who with which would could can said").split(" "));
function words(text) { return text.match(/[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu) || []; }

function extract(text) {
  const sentences = typeof Intl.Segmenter === "function"
    ? [...new Intl.Segmenter("en", {granularity:"sentence"}).segment(text)].map(s => s.segment.trim()).filter(Boolean)
    : (text.match(/[^.!?]+[.!?]*|[.!?]+/g) || [text]).map(s => s.trim()).filter(Boolean);
  const terms = sentences.map(s => words(s.toLowerCase()).filter(w => !stop.has(w)));
  const counts = new Map();
  for (const row of terms) for (const term of row) counts.set(term, (counts.get(term) || 0) + 1);
  const ranked = terms.map((row, i) => ({i, score: row.reduce((n,t) => n + counts.get(t), 0) / Math.max(1, row.length)}));
  const selected = ranked.sort((a,b) => b.score - a.score || a.i - b.i)
    .slice(0, Math.min(3, Math.ceil(sentences.length / 3))).sort((a,b) => a.i - b.i);
  return selected.map(r => sentences[r.i]).join(" ");
}

function reset() {
  if (busy && worker) { worker.terminate(); worker = null; }
  busy = false;
  $("generate").disabled = false;
  $("generate").textContent = "Summarize";
  $("generated").textContent = "";
  $("answer").hidden = true;
  $("empty").hidden = false;
  $("copy").disabled = true;
  $("copy").textContent = "Copy";
  status.textContent = "";
  const count = words(article.value).length;
  $("count").textContent = count.toLocaleString() + (count === 1 ? " word" : " words");
  $("clear").disabled = !article.value;
}
function finish(text, details) {
  busy = false;
  $("generate").disabled = false;
  $("generate").textContent = "Summarize";
  $("generated").textContent = text || "The decoder emitted its end token immediately.";
  $("details").textContent = details;
  $("copy").disabled = !text;
  $("empty").hidden = true;
  $("answer").hidden = false;
  status.textContent = "Summary ready.";
}
function fail(message) {
  reset();
  status.textContent = message;
}
function summarize() {
  const text = article.value.trim();
  if (!words(text).length) {
    fail("Enter an article containing at least one word.");
    article.focus(); return;
  }
  if (method.value === "extract") {
    const summary = extract(text);
    finish(summary, "Key sentences · " + words(summary).length + " words selected from the source");
    return;
  }
  busy = true;
  $("generate").disabled = true;
  $("generate").textContent = "Generating…";
  $("empty").hidden = true;
  status.textContent = "Running the LSTM on your device. The first run downloads the model.";
  try {
    worker ??= new Worker("./worker.mjs", {type:"module"});
    worker.onmessage = ({data}) => {
      if (data.error) return fail(data.error);
      const {summary, used, total, ended} = data.result;
      const unknown = summary.includes("<unk>") ? " <unk> marks a word outside the learned vocabulary." : "";
      finish(summary, "Seq2Seq LSTM · Read " + used + " of " + total + " tokens. " +
        (ended ? "Reached the end token." : "Reached the output limit.") + unknown);
    };
    worker.onerror = () => { worker.terminate(); worker = null; fail("Unable to start the model. Reload the page and try again."); };
    worker.postMessage(text);
  } catch { fail("Your browser could not start the model worker. Try the key-sentence method."); }
}
article.addEventListener("input", reset);
method.addEventListener("change", reset);
$("generate").addEventListener("click", summarize);
$("example").addEventListener("click", () => { article.value = samples[sampleIndex++ % samples.length]; reset(); article.focus(); });
$("clear").addEventListener("click", () => { article.value = ""; reset(); article.focus(); });
$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("generated").textContent); $("copy").textContent = "Copied"; }
  catch { status.textContent = "Select the summary text to copy it manually."; }
});

async function evaluation() {
  if (experiment) return;
  try {
    const response = await fetch("./model/experiment.json");
    if (!response.ok) throw new Error();
    const {metrics, history, config} = await response.json();
    $("numbers").replaceChildren();
    for (const [value,label] of [[config.config.train.toLocaleString(),"Training articles"],[metrics.test_count,"Test articles"],[history.best_epoch,"Selected epoch"]]) {
      const div = document.createElement("div"); div.className = "metric";
      const strong = document.createElement("strong"), name = document.createElement("span");
      strong.textContent = value; name.textContent = label; div.append(strong,name); $("numbers").append(div);
    }
    $("scores").replaceChildren();
    for (const [key,label] of [["rouge1","ROUGE-1"],["rouge2","ROUGE-2"],["rougeL","ROUGE-L"]]) {
      const tr = document.createElement("tr");
      for (const value of [label,metrics.mean_f1.model[key].toFixed(4),metrics.mean_f1.baseline[key].toFixed(4)]) {
        const td = document.createElement("td"); td.textContent = value; tr.append(td);
      }
      $("scores").append(tr);
    }
    experiment = true;
  } catch { $("numbers").textContent = "Results could not be loaded. Reopen Evaluation to retry."; }
}
function route() {
  const section = ["project","evaluation"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "studio";
  for (const page of document.querySelectorAll(".view")) page.hidden = page.id !== section;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + section) link.setAttribute("aria-current","page");
    else link.removeAttribute("aria-current");
  }
  if (section === "evaluation") evaluation();
  document.title = "Foldmark — " + ({studio:"Text summarization studio", evaluation:"Evaluation", project:"Project notes"})[section];
  window.scrollTo(0,0);
}
window.addEventListener("hashchange", route);
reset();
route();
