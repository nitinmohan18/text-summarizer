import {words} from "./extract.mjs";

const $ = id => document.getElementById(id);
const article = $("article"), status = $("status"), method = $("method");
let worker, busy = false, sampleIndex = 0, experiment;
let summaryText = "";

const samples = [
  "A city library has opened a new reading room after a six-month renovation. The reading room seats forty people and will host free evening classes for adults. Staff said the classes were designed for residents who cannot visit the library during working hours. Volunteers helped move the collection while builders installed lighting and repaired the windows. Registration for the first evening class opens on Monday.",
  "A coastal research team has started tracking water temperatures in three local bays. The team placed sensors below the surface to record temperatures throughout the summer. Volunteers will collect sensor readings every two weeks. Researchers hope the temperature records will help explain changes in the timing of fish migrations. The team plans to publish the readings after the season ends."
];
function reset() {
  if (busy && worker) { worker.terminate(); worker = null; }
  busy = false;
  summaryText = "";
  $("generate").disabled = false;
  $("generate").textContent = "Summarize";
  $("generated").replaceChildren();
  $("answer").hidden = true;
  $("copy").disabled = true;
  $("copy").textContent = "Copy text";
  $("length-label").hidden = method.value !== "brief";
  status.textContent = "";
  delete status.dataset.busy;
  const count = words(article.value).length;
  $("count").textContent = count.toLocaleString() + (count === 1 ? " word" : " words");
  $("clear").disabled = !article.value;
  if (article.value.length >= article.maxLength) status.textContent = "Input limit reached (60,000 characters).";
}
function showSource(passage) {
  article.focus();
  article.setSelectionRange(passage.start, passage.end);
  // Reveal the selected span inside a long textarea as well as on the page.
  const before = article.value.slice(0, passage.start);
  const mirror = document.createElement("div");
  const style = getComputedStyle(article);
  Object.assign(mirror.style, {position:"absolute",visibility:"hidden",whiteSpace:"pre-wrap",
    overflowWrap:"break-word",font:style.font,lineHeight:style.lineHeight,boxSizing:"border-box",
    padding:style.padding,width:article.clientWidth+"px"});
  mirror.textContent = before + "\u200b";
  document.body.append(mirror);
  article.scrollTop = Math.max(0, mirror.offsetHeight - article.clientHeight / 2);
  mirror.remove();
}
function finish(result, mode) {
  busy = false;
  delete status.dataset.busy;
  $("generate").disabled = false;
  $("generate").textContent = "Summarize";
  const output = $("generated");
  output.replaceChildren();
  if (result.passages) {
    const passages = result.passages;
    passages.forEach((passage, i) => {
      const line = document.createElement("p");
      line.style.setProperty("--delay", (i * 40) + "ms");
      const reference = document.createElement("button");
      reference.type = "button"; reference.className = "ref";
      reference.textContent = String(i + 1);
      reference.setAttribute("aria-label", "Show source sentence " + (passage.index + 1));
      reference.addEventListener("click", () => showSource(passage));
      line.append(passage.sentence, reference); output.append(line);
    });
    summaryText = passages.map(p => p.sentence).join(" ");
    $("details").textContent = words(summaryText).length + " words · Select a number to see the original passage.";
    if (mode === "rnn") {
      $("details").textContent = result.summary
        ? "Showing Source brief because the LSTM produced unknown words."
        : "Showing Source brief because the LSTM returned an empty prediction.";
      const experiment = document.createElement("details");
      const label = document.createElement("summary");
      label.textContent = "Inspect original LSTM prediction";
      const raw = document.createElement("p");
      raw.textContent = result.summary || "(Empty prediction)";
      experiment.append(label, raw);
      output.append(experiment);
    }
  } else {
    summaryText = result.summary;
    output.textContent = summaryText || "The decoder emitted its end token immediately.";
    $("details").textContent = "Experimental LSTM · Read " + result.used + " of " + result.total +
      " tokens. " + (result.ended ? "Reached the end token." : "Reached the output limit.") +
      (summaryText.includes("<unk>") ? " <unk> marks an unknown word." : "");
  }
  $("answer").hidden = false;
  $("copy").disabled = !summaryText;
  status.textContent = "Summary ready.";
  $("answer").focus({preventScroll:true});
  $("answer").scrollIntoView({block:"nearest",behavior:matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth"});
}
function fail(message) { reset(); status.textContent = message; }
function summarize() {
  if (busy) {
    reset();
    status.textContent = "Generation cancelled.";
    return;
  }
  const text = article.value;
  if (!words(text).length) {
    fail("Enter an article containing at least one word.");
    article.focus(); return;
  }
  const mode = method.value;
  busy = true;
  $("answer").hidden = true;
  $("copy").disabled = true;
  $("generate").textContent = "Cancel";
  status.dataset.busy = "true";
  status.textContent = mode === "brief" ? "Finding the key passages…" : "Running the recurrent model on your device…";
  try {
    worker ??= new Worker("./worker.mjs", {type:"module"});
    const activeWorker = worker;
    worker.onmessage = ({data}) => {
      if (worker !== activeWorker) return;
      if (data.error) return fail(data.error);
      finish(data.result, mode);
    };
    worker.onerror = () => {
      if (worker === activeWorker) fail("Unable to run the model. Reload the page and try again.");
    };
    worker.postMessage({mode,text,length:$("length").value});
  } catch { fail("This browser could not start the model worker. Try a current browser."); }
}
article.addEventListener("input", reset);
method.addEventListener("change", reset);
$("length").addEventListener("change", reset);
$("generate").addEventListener("click", summarize);
$("example").addEventListener("click", () => { article.value = samples[sampleIndex++ % samples.length]; reset(); article.focus(); });
$("clear").addEventListener("click", () => { article.value = ""; reset(); article.focus(); });
$("copy").addEventListener("click", async () => {
  const text = summaryText;
  try {
    await navigator.clipboard.writeText(text);
    if (summaryText === text) $("copy").textContent = "Copied";
  } catch {
    const field = document.createElement("textarea");
    field.value = text;
    field.setAttribute("aria-label","Summary to copy");
    $("generated").append(field);
    field.focus(); field.select();
    field.addEventListener("blur", () => field.remove(), {once:true});
    status.textContent = "Summary selected. Use your device’s Copy command.";
  }
});

async function evaluation() {
  if (experiment) return;
  try {
    const [response, brief] = await Promise.all([fetch("./model/experiment.json"), fetch("./model/brief-evaluation.json")]);
    if (!response.ok || !brief.ok) throw new Error();
    const comparison = (await brief.json()).mean_f1.test;
    $("brief-scores").replaceChildren();
    for (const [key,label] of [["rouge1","ROUGE-1"],["rouge2","ROUGE-2"],["rougeL","ROUGE-L"]]) {
      const row = $("brief-scores").insertRow();
      for (const value of [label,comparison.brief[key].toFixed(4),comparison.previous[key].toFixed(4)]) row.insertCell().textContent = value;
    }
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
function route(event) {
  const section = ["project","evaluation"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "studio";
  for (const page of document.querySelectorAll(".view")) page.hidden = page.id !== section;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + section) link.setAttribute("aria-current","page");
    else link.removeAttribute("aria-current");
  }
  if (section === "evaluation") evaluation();
  document.title = "Foldmark — " + ({studio:"Text summarization studio", evaluation:"Evaluation", project:"Project notes"})[section];
  if (event) $("content").focus({preventScroll:true});
  window.scrollTo(0,0);
}
document.querySelector(".skip").addEventListener("click", event => {
  event.preventDefault();
  $("content").focus();
});
window.addEventListener("hashchange", route);
reset();
route();
