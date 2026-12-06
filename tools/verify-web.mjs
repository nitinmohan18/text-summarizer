// Run from any directory with Node 20+ to verify the deployable model assets.
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {gunzipSync} from "node:zlib";
import {loadModel} from "../website/inference.mjs";
import {extract} from "../website/extract.mjs";
import {makeBrief} from "../website/brief.mjs";

const read = path => readFile(new URL(path, import.meta.url));
const json = async path => JSON.parse(await read(path));
const meta = await json("../website/model/model.json");
const raw = gunzipSync(await read("../website/model/" + meta.weightsFile));
const bytes = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const cases = await json("../artifacts/cpu/review_cases.json");
const module = await WebAssembly.compile(await read("../website/matvec.wasm"));

for (const backend of [module, null]) {
  const predict = loadModel(meta, bytes, backend);
  for (const row of cases) {
    const result = predict(row.article);
    assert.equal(result.summary, row.summary, row.id);
    assert.equal(result.used, row.used_tokens, row.id);
  }
  assert.throws(() => predict("  "), /Enter an article/);
}
assert.equal(extract("Teams planted trees. Teams planted trees."), "Teams planted trees.");
assert.equal(extract(""), "");
const ranker = await json("../website/model/brief-ranker.json");
for (const row of cases) {
  for (const [length, limit] of [["short",1],["standard",3],["detailed",5]]) {
    const brief = makeBrief(row.article, ranker, length);
    assert.ok(brief.length > 0 && brief.length <= limit);
    let previous = -1;
    for (const passage of brief) {
      assert.equal(row.article.slice(passage.start,passage.end), passage.sentence);
      assert.ok(passage.start > previous);
      previous = passage.end - 1;
    }
  }
}
assert.deepEqual(makeBrief("   ",ranker),[]);
console.log(`Passed both inference backends on ${cases.length} saved outputs and extraction edge cases.`);
