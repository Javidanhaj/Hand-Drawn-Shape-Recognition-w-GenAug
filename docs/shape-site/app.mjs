import {classes, generate, loadModels, predict} from "./models.mjs";
import {detect, showDetections} from "./detector.mjs";
import {createCamera} from "./camera.mjs";

const get = id => document.getElementById(id);
const drawing = get("drawing");
const pen = drawing.getContext("2d");
const photo = get("photo");
const status = get("prediction-status");
const camera = createCamera(get);
let multiple = false;
let detectorBusy = false;
let mode = "draw";
let pointer = null;
let models;
let photoReady = false;
let photoRequest = 0;

function modeButton(next) {
  if (mode === "camera" && next !== "camera") camera.clear();
  mode = next;
  for (const option of ["draw", "upload", "camera"]) {
    get(option + "-mode").setAttribute("aria-pressed", option === next);
    get(option + "-panel").hidden = option !== next;
  }
  resetPrediction();
}

function resetPrediction(message) {
  status.textContent = message || (multiple
    ? "Add a drawing or photo with several shapes to see their detection boxes."
    : "Draw, upload, or capture a shape to compare the two classifiers.");
  get("detection-results").hidden = true;
  get("detection-list").replaceChildren();
  for (const name of ["a", "b"]) {
    get("top-" + name).textContent = "—";
    get("scores-" + name).replaceChildren();
  }
  get("preview-wrap").hidden = true;
}

function point(event) {
  const bounds = drawing.getBoundingClientRect();
  return [(event.clientX - bounds.left) * drawing.width / bounds.width,
          (event.clientY - bounds.top) * drawing.height / bounds.height];
}

pen.strokeStyle = "#141a23";
pen.fillStyle = "#141a23";
pen.lineWidth = 5;
pen.lineCap = "round";
pen.lineJoin = "round";

drawing.addEventListener("pointerdown", event => {
  if (pointer !== null || event.button !== 0) return;
  pointer = event.pointerId;
  drawing.setPointerCapture(pointer);
  const [x, y] = point(event);
  pen.beginPath();
  pen.arc(x, y, pen.lineWidth / 2, 0, 2 * Math.PI);
  pen.fill();
  pen.beginPath();
  pen.moveTo(x, y);
});
drawing.addEventListener("pointermove", event => {
  if (event.pointerId !== pointer) return;
  const [x, y] = point(event);
  pen.lineTo(x, y);
  pen.stroke();
  pen.beginPath();
  pen.moveTo(x, y);
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
  drawing.addEventListener(name, event => {
    if (event.pointerId === pointer) pointer = null;
  });
}

async function showPhoto(url) {
  const request = ++photoRequest;
  photoReady = false;
  photo.hidden = true;
  get("photo-hint").hidden = false;
  get("photo-hint").textContent = "Loading photo…";
  modeButton("upload");
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
    if (request !== photoRequest) return;
    photo.src = image.src;
    await photo.decode();
    if (request !== photoRequest) return;
    photoReady = true;
    photo.hidden = false;
    get("photo-hint").hidden = true;
  } catch {
    if (request !== photoRequest) return;
    get("photo-hint").textContent = "This photo could not be opened. Try a PNG or JPEG.";
  }
}

get("draw-mode").addEventListener("click", () => modeButton("draw"));
get("upload-mode").addEventListener("click", () => modeButton("upload"));
get("camera-mode").addEventListener("click", () => modeButton("camera"));
for (const choice of document.querySelectorAll('input[name="task"]')) {
  choice.addEventListener("change", () => {
    multiple = choice.value === "multiple";
    get("prediction-title").textContent = multiple ? "Multi-shape detection" : "Model predictions";
    get("model-results").hidden = multiple;
    get("crowded-option").hidden = !multiple;
    get("classify").textContent = multiple ? "Detect shapes" : "Classify shape";
    resetPrediction();
  });
}
get("file").addEventListener("change", async event => {
  if (!event.target.files.length) return;
  const url = URL.createObjectURL(event.target.files[0]);
  try {
    await showPhoto(url);
  } finally {
    URL.revokeObjectURL(url);
  }
});
get("example").addEventListener("click", () =>
  showPhoto(new URL(multiple ? "./multi-example.png" : "./example.png", import.meta.url).href));
get("clear").addEventListener("click", () => {
  if (mode === "draw") {
    pen.clearRect(0, 0, drawing.width, drawing.height);
  } else if (mode === "camera") {
    camera.clear();
  } else {
    photoRequest++;
    photoReady = false;
    photo.hidden = true;
    photo.removeAttribute("src");
    get("photo-hint").hidden = false;
    get("photo-hint").textContent = "Choose a photo of one shape on light paper.";
    get("file").value = "";
  }
  resetPrediction();
});

function percentile(sorted, fraction) {
  const position = (sorted.length - 1) * fraction;
  const lo = Math.floor(position);
  return sorted[lo] + (sorted[Math.ceil(position)] - sorted[lo]) * (position - lo);
}

function prepareImage(input) {
  const inputWidth = input.naturalWidth || input.width;
  const inputHeight = input.naturalHeight || input.height;
  if (Math.min(inputWidth, inputHeight) < 16) throw new Error("Use a larger image.");
  const scale = Math.min(1, 750 / Math.max(inputWidth, inputHeight));
  const frame = document.createElement("canvas");
  const width = frame.width = Math.round(inputWidth * scale);
  const height = frame.height = Math.round(inputHeight * scale);
  const context = frame.getContext("2d", {willReadFrequently: true});
  context.fillStyle = "#fff";
  context.fillRect(0, 0, width, height);
  context.imageSmoothingQuality = "high";
  context.drawImage(input, 0, 0, width, height);

  const rgba = context.getImageData(0, 0, width, height).data;
  const gray = new Uint8Array(width * height);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = Math.round(.299 * rgba[4*i] + .587 * rgba[4*i+1] + .114 * rgba[4*i+2]);
  }
  const paper = percentile(gray.slice().sort(), .85);
  const minimumInk = Math.max(24, paper * .2);
  const xs = [], ys = [], strokes = [];
  const edgeX = Math.max(1, Math.floor(width / 50));
  const edgeY = Math.max(1, Math.floor(height / 50));
  for (let y = edgeY; y < height - edgeY; y++) {
    for (let x = edgeX; x < width - edgeX; x++) {
      const ink = paper - gray[y * width + x];
      if (ink >= minimumInk) {
        xs.push(x);
        ys.push(y);
        strokes.push(ink);
      }
    }
  }
  if (strokes.length < Math.max(12, gray.length * .0004)) {
    throw new Error("No clear drawing found. Draw one shape with a dark line.");
  }
  if (strokes.length > gray.length * .55) throw new Error("Use one shape on a plain, light background.");
  const numeric = (a, b) => a - b;
  xs.sort(numeric);
  ys.sort(numeric);
  const x0 = Math.floor(percentile(xs, .0015));
  const x1 = Math.floor(percentile(xs, .9985));
  const y0 = Math.floor(percentile(ys, .0015));
  const y1 = Math.floor(percentile(ys, .9985));
  if (Math.min(x1 - x0, y1 - y0) < 5) throw new Error("Draw one complete shape with a little space around it.");

  const cropWidth = x1 - x0 + 1;
  const cropHeight = y1 - y0 + 1;
  const span = Math.max(cropWidth, cropHeight);
  const side = span + 2 * Math.max(2, Math.round(span * .14));
  const contrast = Math.max(35, percentile(strokes.sort(numeric), .95));
  const pad = document.createElement("canvas");
  pad.width = pad.height = side;
  const padContext = pad.getContext("2d");
  padContext.fillStyle = "#000";
  padContext.fillRect(0, 0, side, side);
  const crop = padContext.createImageData(cropWidth, cropHeight);
  for (let y = 0; y < cropHeight; y++) {
    for (let x = 0; x < cropWidth; x++) {
      const ink = (paper - gray[(y0 + y) * width + x0 + x] - 10) / contrast;
      const pixel = 4 * (y * cropWidth + x);
      const intensity = Math.floor(Math.min(1, Math.max(0, ink)) * 255);
      crop.data[pixel] = crop.data[pixel + 1] = crop.data[pixel + 2] = intensity;
      crop.data[pixel + 3] = 255;
    }
  }
  padContext.putImageData(crop, Math.floor((side - cropWidth) / 2), Math.floor((side - cropHeight) / 2));
  const tile = document.createElement("canvas");
  tile.width = tile.height = 32;
  const tileContext = tile.getContext("2d", {willReadFrequently: true});
  tileContext.imageSmoothingQuality = "high";
  tileContext.drawImage(pad, 0, 0, 32, 32);
  const resized = tileContext.getImageData(0, 0, 32, 32).data;
  return Float32Array.from({length: 1024}, (_, i) => resized[4*i] / 255);
}

function showPixels(canvas, pixels) {
  const context = canvas.getContext("2d");
  const image = context.createImageData(32, 32);
  pixels.forEach((value, index) => {
    const white = Math.round(255 * (1 - value));
    const p = index * 4;
    image.data[p] = image.data[p + 1] = image.data[p + 2] = white;
    image.data[p + 3] = 255;
  });
  context.putImageData(image, 0, 0);
}

function showScores(name, probabilities) {
  const sorted = classes.map((shape, i) => ({shape, score: probabilities[i]}))
    .sort((a, b) => b.score - a.score);
  get("top-" + name).textContent = sorted[0].shape;
  const rows = sorted.map(({shape, score}) => {
    const row = document.createElement("li");
    const label = document.createElement("span");
    const amount = document.createElement("span");
    const track = document.createElement("div");
    const fill = document.createElement("i");
    label.textContent = shape;
    amount.textContent = (100 * score).toFixed(1) + "%";
    track.className = "score-track";
    track.setAttribute("aria-hidden", "true");
    fill.style.width = amount.textContent;
    track.append(fill);
    row.append(label, amount, track);
    return row;
  });
  get("scores-" + name).replaceChildren(...rows);
  return sorted[0].shape;
}

get("classify").addEventListener("click", async () => {
  if (detectorBusy) return;
  const action = get("classify");
  try {
    if (mode === "upload" && !photoReady) throw new Error("Choose a photo and wait for it to load.");
    if (mode === "camera" && !camera.frame) throw new Error("Start the camera and capture a photo first.");
    const input = mode === "draw" ? drawing : mode === "upload" ? photo : camera.frame;
    if (multiple) {
      detectorBusy = true;
      action.disabled = true;
      const activeMode = mode;
      const inputSnapshot = document.createElement("canvas");
      const width = input.naturalWidth || input.width;
      const height = input.naturalHeight || input.height;
      const scale = Math.min(1, 900 / Math.max(width, height));
      inputSnapshot.width = Math.round(width * scale);
      inputSnapshot.height = Math.round(height * scale);
      const context = inputSnapshot.getContext("2d");
      context.fillStyle = "white";
      context.fillRect(0, 0, inputSnapshot.width, inputSnapshot.height);
      context.drawImage(input, 0, 0, inputSnapshot.width, inputSnapshot.height);
      resetPrediction("Detecting shapes…");
      const detections = await detect(window.tf, inputSnapshot, get("crowded").checked);
      if (!multiple || activeMode !== mode) return;
      showDetections(get("detection-view"), get("detection-list"), inputSnapshot, detections);
      get("detection-results").hidden = false;
      status.textContent = detections.length
        ? "Detected " + detections.length + (detections.length === 1 ? " shape." : " shapes.")
        : "No shapes detected. Try distinct outlines with space between them.";
      return;
    }
    const prepared = prepareImage(input);
    const [a, b] = predict(window.tf, models, prepared);
    showPixels(get("preview"), prepared);
    get("preview-wrap").hidden = false;
    const topA = showScores("a", a);
    const topB = showScores("b", b);
    status.textContent = topA === topB ? "Both models predict " + topA + "." : "The models predict different shapes.";
  } catch (error) {
    resetPrediction(error.message);
  } finally {
    detectorBusy = false;
    action.disabled = false;
  }
});

get("generate").addEventListener("click", async () => {
  const button = get("generate");
  const classIndex = Number(get("shape-class").value);
  const gallery = get("gallery");
  button.disabled = true;
  try {
    await new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)));
    const samples = generate(window.tf, models.decoder, classIndex);
    const canvases = Array.from({length: 8}, (_, i) => {
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 32;
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", "Generated " + classes[classIndex] + " " + (i + 1));
      showPixels(canvas, samples.subarray(i * 1024, (i + 1) * 1024));
      return canvas;
    });
    gallery.replaceChildren(...canvases);
  } catch {
    gallery.textContent = "Generation failed. Try reloading the page.";
  } finally {
    button.disabled = false;
  }
});

try {
  if (!window.tf) throw new Error("TensorFlow.js failed to load.");
  models = await loadModels(window.tf);
  get("model-status").textContent = "Models ready";
  get("model-status").dataset.ready = "true";
  get("classify").disabled = get("generate").disabled = false;
} catch (error) {
  console.error(error);
  get("model-status").textContent = "Could not load the models. Reload this page to retry.";
}
