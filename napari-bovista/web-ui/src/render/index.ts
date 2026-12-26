// What draws the frames that Python sends: bovista, or a video decoder.
import type { Render } from '../store';

export interface Renderer {
  /** Draws a message, and resolves to the answer for Python. */
  show(message: unknown): Promise<Record<string, unknown>>;
}

export async function startRenderer(
  kind: Render, canvas: HTMLCanvasElement, fail: (error: unknown) => void,
): Promise<Renderer> {
  // @ts-ignore: plain JavaScript
  const { start } = kind === 'server' ? await import('./video.js') : await import('./browser.js');
  return start(canvas, fail);
}
