export const classes = ["circle", "square", "triangle", "star", "heart"];

const layerFactories = {
  Conv2D: "conv2d",
  Conv2DTranspose: "conv2dTranspose",
  MaxPooling2D: "maxPooling2d",
  Flatten: "flatten",
  Dense: "dense",
  Reshape: "reshape",
};

export function createModels(tf, specs, binary) {
  const values = new Float32Array(binary);
  return Object.fromEntries(Object.entries(specs).map(([name, spec]) => {
    const model = tf.sequential();
    spec.layers.forEach(({type, config, weights}, i) => {
      const options = i === 0 ? {...config, inputShape: spec.inputShape} : config;
      const layer = tf.layers[layerFactories[type]](options);
      model.add(layer);
      if (weights.length) {
        tf.tidy(() => {
          layer.setWeights(weights.map(({start, length, shape}) =>
            tf.tensor(values.subarray(start, start + length), shape)));
        });
      }
    });
    return [name, model];
  }));
}

export async function loadModels(tf) {
  await tf.ready();
  const [structure, weights] = await Promise.all([
    fetch(new URL("./models/models.json", import.meta.url)),
    fetch(new URL("./models/weights.bin", import.meta.url)),
  ]);
  if (!structure.ok || !weights.ok) throw new Error("A model file failed to load.");
  return createModels(tf, await structure.json(), await weights.arrayBuffer());
}

export function predict(tf, models, pixels) {
  return tf.tidy(() => {
    const input = tf.tensor4d(pixels, [1, 32, 32, 1]);
    return [models.cnn_a, models.cnn_b].map(model => Array.from(model.predict(input).dataSync()));
  });
}

export function generate(tf, decoder, classIndex, count = 8) {
  return tf.tidy(() => {
    const latentSize = decoder.inputs[0].shape[1] - classes.length;
    const latent = tf.randomNormal([count, latentSize]);
    const labels = tf.oneHot(tf.fill([count], classIndex, "int32"), classes.length);
    const inputs = tf.concat([latent, labels], 1);
    return Float32Array.from(decoder.predict(inputs).dataSync());
  });
}
