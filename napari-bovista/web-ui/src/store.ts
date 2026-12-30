// What Python last told the page. web/session.py makes these.
import { useSyncExternalStore } from 'react';

export interface Colormap { name: string; label: string; colors: string[]; categorical: boolean }

interface ControlBase { name: string; label: string; section: string; hint?: string }
export type Control = ControlBase & (
  | { kind: 'range'; value: number; min: number; max: number; step: number }
  | { kind: 'number'; value: number; min: number; step: number }
  | { kind: 'select'; value: string; options: [string, string][] }
  | { kind: 'switch'; value: boolean }
  | { kind: 'color'; value: string }
  | { kind: 'colormap'; value: Colormap }
  | { kind: 'contrast'; value: [number, number]; min: number; max: number; step: number; auto: boolean | null }
  | { kind: 'label'; value: number; min: number; max: number; color: string | null }
);

export interface Layer {
  id: string; name: string; type: string; visible: boolean; selected: boolean; loaded: boolean;
}

export interface ActiveLayer {
  id: string; mode: string; modes: string[]; canUndo: boolean | null; canRedo: boolean;
  selectedData: number; controls: Control[];
}

export interface DimSlider { axis: number; label: string; step: number; steps: number; point: number; unit: string }

export interface ViewerState {
  /** The canvas's height and width, if napari has a window too. That decides them, rather than the page. */
  size: [number, number] | null;
  ndisplay: 2 | 3;
  grid: boolean;
  /** How see-through layers behind each other can be drawn in 3D. `setting` is for the command. */
  transparencies: { label: string; setting: Record<string, unknown>; chosen: boolean }[];
  zoom: number;
  overlays: Record<string, boolean>;
  cursor: string;
  /** The axis. */
  playing: number | null;
  sliders: DimSlider[];
  layers: Layer[];
  active: ActiveLayer | null;
  /** How many pages only look. This one knows if it has control. */
  spectators?: number;
  /** Whether the camera is that of the one who has control. Only if this page may just look. */
  following?: boolean;
}

export interface Shortcut { layer: string | null; keys: string[][] }

export interface ConsoleOutput { kind: 'text' | 'error' | 'image'; text: string }
export interface ConsoleCell { id: number; number: number; code: string; outputs: ConsoleOutput[]; isRunning: boolean }

/** What web/console.py last sent. */
export interface ConsoleState {
  cells: ConsoleCell[];
  /** That what was entered isn't finished. */
  incomplete?: { indent: number };
  completions?: { request: number; start: number; matches: string[] };
}

/** What draws: this page, or napari's computer, which then sends video. */
export type Render = 'browser' | 'server';

export interface Store {
  /** That this page has its own camera and can't change anything else. Python refuses the rest too. */
  isViewOnly: boolean;
  render: Render | null;
  /** All that are possible here, including the current one. */
  renders: Render[];
  /** Null if napari was started without. */
  console: ConsoleState | null;
  /** The one the page asked for. */
  script: { isRunning: boolean; error?: string };
  viewer: ViewerState | null;
  catalog: { colormaps: Colormap[]; shortcuts: Shortcut[]; overlays: { name: string; label: string }[] };
  thumbnails: Record<string, string>;
  status: { layer: string; text: string };
  stats: { frames: number; bytes: number };
  /** Why there's no picture, if there isn't. */
  problem: { title: string; text: string; canReload: boolean; isDrawing?: boolean } | null;
}

let store: Store = {
  isViewOnly: false,
  render: null,
  renders: [],
  console: null,
  script: { isRunning: false },
  viewer: null,
  catalog: { colormaps: [], shortcuts: [], overlays: [] },
  thumbnails: {},
  status: { layer: '', text: '' },
  stats: { frames: 0, bytes: 0 },
  problem: null,
};
const listeners = new Set<() => void>();

export const getStore = () => store;

export function setStore(change: Partial<Store>) {
  store = { ...store, ...change };
  listeners.forEach((listener) => listener());
}

/** Part of the store. `select` has to return the same object as long as nothing changed. */
export function useStore<T>(select: (store: Store) => T): T {
  return useSyncExternalStore((listener) => {
    listeners.add(listener);
    return () => listeners.delete(listener);
  }, () => select(store));
}
