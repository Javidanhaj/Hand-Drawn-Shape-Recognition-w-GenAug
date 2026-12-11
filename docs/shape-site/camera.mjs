export function createCamera(get) {
  const video = get("camera-video");
  const frame = get("camera-frame");
  const status = get("camera-status");
  const start = get("camera-start");
  const capture = get("camera-capture");
  const stop = get("camera-stop");
  let stream;
  let requestId = 0;
  let captured = false;

  function stopStream() {
    stream?.getTracks().forEach(track => track.stop());
    stream = undefined;
    video.srcObject = null;
    video.hidden = true;
    start.hidden = false;
    start.disabled = false;
    capture.hidden = stop.hidden = true;
  }

  function clear() {
    requestId++;
    stopStream();
    captured = false;
    frame.hidden = true;
    status.textContent = "Start the camera to capture a photo.";
  }

  start.addEventListener("click", async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      status.textContent = "Camera access requires HTTPS or localhost. You can also upload a photo.";
      return;
    }
    const request = ++requestId;
    captured = false;
    frame.hidden = true;
    start.disabled = true;
    status.textContent = "Allow camera access in your browser.";
    try {
      const active = await navigator.mediaDevices.getUserMedia({
        video: {facingMode: {ideal: "environment"}, width: {ideal: 960}}, audio: false,
      });
      if (request !== requestId) {
        active.getTracks().forEach(track => track.stop());
        return;
      }
      stream = active;
      video.srcObject = stream;
      await video.play();
      if (request !== requestId) return;
      video.hidden = false;
      start.hidden = true;
      capture.hidden = stop.hidden = false;
      status.textContent = "Center the paper in view, then capture a photo.";
    } catch (error) {
      if (request !== requestId) return;
      stopStream();
      status.textContent = error.name === "NotAllowedError"
        ? "Camera permission was denied. Allow it in your browser or upload a photo."
        : "No camera is available. Try uploading a photo instead.";
    }
  });

  capture.addEventListener("click", () => {
    if (!video.videoWidth || !video.videoHeight) return;
    frame.width = video.videoWidth;
    frame.height = video.videoHeight;
    frame.getContext("2d").drawImage(video, 0, 0);
    captured = true;
    frame.hidden = false;
    stopStream();
    start.textContent = "Retake photo";
    status.textContent = "Photo captured. Run recognition below.";
  });
  stop.addEventListener("click", clear);
  window.addEventListener("pagehide", clear);
  return {clear, get frame() { return captured ? frame : null; }};
}

