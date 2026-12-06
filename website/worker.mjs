import {loadModel} from "./inference.mjs";

import {makeBrief} from "./brief.mjs";

let predict, ranker;
async function sourceBrief(text, length) {
  ranker ??= await readAsset("./model/brief-ranker.json").then(r => r.json());
  return makeBrief(text, ranker, length);
}
async function readAsset(path) {
  const response = await fetch(new URL(path, import.meta.url), {
    signal: typeof AbortSignal.timeout === "function" ? AbortSignal.timeout(45000) : undefined
  });
  if (!response.ok) throw new Error("Could not load the model. Check your connection and try again.");
  return response;
}
self.onmessage = async ({data}) => {
  try {
    if (data.mode === "brief") {
      self.postMessage({result:{passages:await sourceBrief(data.text,data.length)}});
      return;
    }
    if (!predict) {
      const [metadata, module] = await Promise.all([
        readAsset("./model/model.json").then(r => r.json()),
        readAsset("./matvec.wasm").then(r => r.arrayBuffer()).then(b => WebAssembly.compile(b)).catch(() => null)
      ]);
      const packed = await readAsset("./model/" + metadata.weightsFile);
      const stream = packed.body.pipeThrough(new DecompressionStream("gzip"));
      const weights = await new Response(stream).arrayBuffer();
      predict = loadModel(metadata, weights, module);
    }
    const result = predict(data.text);
    if (!result.summary.trim() || result.summary.includes("<unk>")) {
      result.passages = await sourceBrief(data.text, "standard");
    }
    self.postMessage({result});
  } catch (error) {
    self.postMessage({error: error.message});
  }
};
