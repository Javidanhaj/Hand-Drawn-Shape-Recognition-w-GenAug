import {classes, createModels} from "./models.mjs";

const size = 128;
const grid = 16;
const channels = 5 + classes.length;
const colors = ["#144eaa", "#9228ad", "#056848", "#b13620", "#494a09"];
let detector;

async function loadDetector(tf) {
  const [model, weights] = await Promise.all([
    fetch(new URL("./detector/model.json", import.meta.url)),
    fetch(new URL("./detector/weights.bin", import.meta.url)),
  ]);
  if (!model.ok || !weights.ok) throw new Error("The detector could not load. Try again.");
  return createModels(tf, await model.json(), await weights.arrayBuffer()).detector;
}

function imageForDetector(input, region, enhance) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const context = canvas.getContext("2d", {willReadFrequently: true});
  const scale = Math.min(size / region.width, size / region.height);
  const width = Math.round(region.width * scale);
  const height = Math.round(region.height * scale);
  const left = Math.floor((size - width) / 2);
  const top = Math.floor((size - height) / 2);
  context.fillStyle = "#fff";
  context.fillRect(0, 0, size, size);
  context.imageSmoothingQuality = "high";
  context.drawImage(input, region.x, region.y, region.width, region.height, left, top, width, height);
  const rgba = context.getImageData(0, 0, size, size).data;
  const pixels = Float32Array.from({length: size * size}, (_, i) =>
    (.299 * rgba[4*i] + .587 * rgba[4*i+1] + .114 * rgba[4*i+2]) / 255);
  if (enhance) {
    // Estimate the paper brightness from a local average and darken ink.
    const stride = size + 1;
    const summed = new Float32Array(stride * stride);
    for (let row = 0; row < size; row++) {
      let line = 0;
      for (let col = 0; col < size; col++) {
        line += pixels[row * size + col];
        summed[(row + 1) * stride + col + 1] = summed[row * stride + col + 1] + line;
      }
    }
    for (let row = top; row < top + height; row++) {
      for (let col = left; col < left + width; col++) {
        const loX = Math.max(left, col - 5), hiX = Math.min(left + width, col + 6);
        const loY = Math.max(top, row - 5), hiY = Math.min(top + height, row + 6);
        const total = summed[hiY * stride + hiX] - summed[loY * stride + hiX]
          - summed[hiY * stride + loX] + summed[loY * stride + loX];
        const ink = total / ((hiX - loX) * (hiY - loY)) - pixels[row * size + col];
        pixels[row * size + col] = Math.max(0, .91 - 4.4 * Math.max(0, ink - .015));
      }
    }
  }
  return {pixels, width, height, left, top};
}

function boxIou(a, b) {
  const intersection = Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0))
    * Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
  const area = box => (box.x1 - box.x0) * (box.y1 - box.y0);
  return intersection / Math.max(1e-8, area(a) + area(b) - intersection);
}

export function decodeDetections(output, content, threshold = .35) {
  const candidates = [];
  const sigmoid = value => 1 / (1 + Math.exp(-value));
  const clip = value => Math.max(0, Math.min(1, value));
  for (let row = 0; row < grid; row++) {
    for (let col = 0; col < grid; col++) {
      const start = (row * grid + col) * channels;
      const objectness = sigmoid(output[start + 4]);
      if (objectness < threshold) continue;
      const scores = output.subarray(start + 5, start + channels);
      const best = Math.max(...scores);
      const label = scores.indexOf(best);
      const score = objectness / scores.reduce((sum, value) => sum + Math.exp(value - best), 0);
      if (score < threshold) continue;
      const width = size * sigmoid(output[start + 2]);
      const height = size * sigmoid(output[start + 3]);
      const centerX = size * (col + sigmoid(output[start])) / grid;
      const centerY = size * (row + sigmoid(output[start + 1])) / grid;
      if (centerX < content.left || centerX >= content.left + content.width
        || centerY < content.top || centerY >= content.top + content.height) continue;
      candidates.push({
        label, score,
        x0: clip((centerX - width / 2 - content.left) / content.width),
        y0: clip((centerY - height / 2 - content.top) / content.height),
        x1: clip((centerX + width / 2 - content.left) / content.width),
        y1: clip((centerY + height / 2 - content.top) / content.height),
      });
    }
  }
  candidates.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of candidates) {
    if (kept.every(other => other.label !== box.label || boxIou(box, other) <= .35)) kept.push(box);
  }
  return kept;
}

export async function detect(tf, input, crowded = false) {
  detector ??= loadDetector(tf).catch(error => {
    detector = undefined;
    throw error;
  });
  const model = await detector;
  const regions = [{x: 0, y: 0, width: input.width, height: input.height}];
  if (crowded) {
    const width = Math.ceil(input.width * .64);
    const height = Math.ceil(input.height * .64);
    for (const y of [0, input.height - height]) {
      for (const x of [0, input.width - width]) regions.push({x, y, width, height});
    }
  }
  const candidates = [];
  for (const region of regions) {
    const content = imageForDetector(input, region, crowded);
    const output = tf.tidy(() =>
      Float32Array.from(model.predict(tf.tensor4d(content.pixels, [1, size, size, 1])).dataSync()));
    for (const box of decodeDetections(output, content, crowded ? .43 : .35)) {
      const mapped = {
        label: box.label, score: box.score,
        x0: (region.x + box.x0 * region.width) / input.width,
        y0: (region.y + box.y0 * region.height) / input.height,
        x1: (region.x + box.x1 * region.width) / input.width,
        y1: (region.y + box.y1 * region.height) / input.height,
      };
      if (!crowded || (mapped.x1 - mapped.x0 <= .28 && mapped.y1 - mapped.y0 <= .28)) candidates.push(mapped);
    }
  }
  if (!crowded) return candidates;
  const kept = [];
  for (const box of candidates.sort((a, b) => b.score - a.score)) {
    if (kept.every(other => boxIou(box, other) <= .32)) kept.push(box);
  }
  return kept;
}

export function showDetections(canvas, list, input, boxes) {
  canvas.width = input.width;
  canvas.height = input.height;
  const context = canvas.getContext("2d");
  context.drawImage(input, 0, 0);
  const font = Math.max(10, Math.round(canvas.width * .024));
  context.font = "600 " + font + "px system-ui";
  context.lineWidth = Math.max(1.5, canvas.width / 260);
  const entries = [];
  for (const box of boxes) {
    const name = classes[box.label];
    const score = Math.round(box.score * 100) + "%";
    const text = name + " " + score;
    const x = Math.round(box.x0 * canvas.width);
    const y = Math.round(box.y0 * canvas.height);
    const w = (box.x1 - box.x0) * canvas.width;
    const h = (box.y1 - box.y0) * canvas.height;
    const labelY = Math.max(0, y - font - 5);
    const labelWidth = Math.ceil(context.measureText(text).width) + 10;
    const labelX = Math.max(0, Math.min(x, canvas.width - labelWidth));
    context.strokeStyle = context.fillStyle = colors[box.label];
    context.strokeRect(x, y, w, h);
    context.fillRect(labelX, labelY, labelWidth, font + 5);
    context.fillStyle = "#fff";
    context.fillText(text, labelX + 5, labelY + font);
    const entry = document.createElement("li");
    entry.textContent = text;
    entries.push(entry);
  }
  list.replaceChildren(...entries);
}

