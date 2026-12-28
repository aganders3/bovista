// Reads the messages that web/remote.py explains.

const ARRAYS = { float32: Float32Array, uint32: Uint32Array, uint16: Uint16Array, uint8: Uint8Array };

/** The message, with typed arrays that have a `shape`. */
export function decode(buffer) {
  const length = new DataView(buffer).getUint32(0, true);
  const text = new TextDecoder().decode(new Uint8Array(buffer, 4, length));
  return JSON.parse(text, (key, value) => {
    if (!value?.$array) return value;
    const [dtype, shape, offset] = value.$array;
    const array = new ARRAYS[dtype](buffer, 4 + length + offset, shape.reduce((a, b) => a * b, 1));
    array.shape = shape;
    return array;
  });
}
