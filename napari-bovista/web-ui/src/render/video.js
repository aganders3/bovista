// Shows the video and images that web/video.py makes.

// Decoders can ignore bad data without an error.
const TIMEOUT_MS = 3000;

/** Decodes one frame at a time. */
class Decoder {
  constructor(codec) {
    this.decoder = new VideoDecoder({
      output: (frame) => this.resolve(frame),
      error: (error) => this.reject(error),
    });
    this.decoder.configure({ codec, optimizeForLatency: true });
    this.isFirst = true;
  }

  decode(data) {
    let timer;
    const decoded = new Promise((resolve, reject) => {
      timer = setTimeout(() => reject(new Error('the decoder gave no picture')), TIMEOUT_MS);
      Object.assign(this, { resolve, reject });
      this.decoder.decode(new EncodedVideoChunk({
        type: this.isFirst ? 'key' : 'delta', timestamp: performance.now() * 1000, data,
      }));
      this.isFirst = false;
    });
    return decoded.finally(() => clearTimeout(timer));
  }

  close() {
    if (this.decoder.state !== 'closed') this.decoder.close();
  }
}

export async function start(canvas) {
  if (!window.VideoDecoder) {
    throw new Error("This browser doesn't support WebCodecs, or the page isn't at localhost or https.");
  }
  const context = canvas.getContext('2d', { alpha: false });
  let decoder;

  const show = async ({ video, size, codec, image, top }) => {
    if (image) {
      const bitmap = await createImageBitmap(new Blob([image], { type: 'image/png' }));
      context.drawImage(bitmap, 0, top);
      bitmap.close();
      return {};
    }
    let frame;
    try {
      if (codec) {
        decoder?.close();
        decoder = new Decoder(codec);
      }
      frame = await decoder.decode(video);
    } catch (error) {
      // starting again helps, unless this was the start
      throw Object.assign(new Error(`Can't show the video: ${error.message}`), { isFinal: Boolean(codec) });
    }
    const [width, height] = size;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    context.drawImage(frame, 0, 0); // it can be a pixel larger, which is cut off
    frame.close();
    return {};
  };
  const capture = () => new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
  return { show, capture };
}
