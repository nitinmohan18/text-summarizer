// Use the exact browser sentence segmentation and features for training and scoring.
import fs from "node:fs";
import readline from "node:readline";
import {analyze, makeBrief} from "../website/brief.mjs";
import {extract, words} from "../website/extract.mjs";

const [mode, corpus, output, modelFile] = process.argv.slice(2);
const stream = fs.createWriteStream(output);
const model = modelFile && JSON.parse(fs.readFileSync(modelFile));
const grams = tokens => new Set(tokens.slice(1).map((w,i) => tokens[i] + " " + w));
function f1(a,b) {
  let matched = 0;
  for (const w of a) if (b.has(w)) matched++;
  return 2 * matched / Math.max(1, a.size + b.size);
}
for await (const line of readline.createInterface({input:fs.createReadStream(corpus)})) {
  const {article,highlights} = JSON.parse(line);
  let record;
  if (mode === "train") {
    const refs = highlights.toLowerCase().split(/\n+/).map(s => words(s)).filter(s => s.length)
      .map(tokens => [new Set(tokens), grams(tokens)]);
    record = analyze(article).map(row => {
      const uni = new Set(row.lower), bi = grams(row.lower);
      const target = Math.max(0,...refs.map(([u,b]) => 0.55*f1(uni,u) + 0.45*f1(bi,b)));
      return [...row.features, target];
    });
  } else {
    record = [highlights, extract(article), makeBrief(article,model).map(r => r.sentence).join(" ")];
  }
  if (!stream.write(JSON.stringify(record)+"\n")) await new Promise(resolve => stream.once("drain",resolve));
}
stream.end();
