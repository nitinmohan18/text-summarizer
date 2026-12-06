import {loadModel} from "./inference.mjs";

let predict;
async function readAsset(path) {
  const response = await fetch(new URL(path, import.meta.url));
  if (!response.ok) throw new Error("Could not load the model. Check your connection and try again.");
  return response;
}
self.onmessage = async ({data}) => {
  try {
    if (!predict) {
      const [metadata, weights] = await Promise.all([
        readAsset("./model/model.json").then(r => r.json()),
        readAsset("./model/weights.bin").then(r => r.arrayBuffer())
      ]);
      predict = loadModel(metadata, weights);
    }
    self.postMessage({result: predict(data)});
  } catch (error) {
    self.postMessage({error: error.message});
  }
};
