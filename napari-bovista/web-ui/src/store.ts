// What Python last told the page. web/session.py makes these.
import { useSyncExternalStore } from 'react';

export interface Colormap { name: string; label: string; colors: string[]; categorical: boolean }

interface ControlBase { name: string; label: string; section: string; hint?: string }
export type Control = ControlBase & (
  | { kind: 'range'; value: number; min: number; max: number; step: number }
  | { kind: 'number'; value: number; min: number; max: number | null; step: number }
  | { kind: 'select'; value: string; options: [string, string][] }
  | { kind: 'switch'; value: boolean }
  | { kind: 'color'; value: string }
  | { kind: 'colormap'; value: Colormap }
  | { kind: 'contrast'; value: [number, number]; min: number; max: number; step: number; auto: boolean | null }
  | { kind: 'label'; value: number; min: number; max: number; color: string | null }
);

export interface Layer {
  id: string; name: string; type: string; visible: boolean; selected: boolean; active: boolean; loaded: boolean;
}

export interface ActiveLayer {
  id: string; mode: string; modes: string[]; isRgb: boolean; canUndo: boolean | null; canRedo: boolean;
  selectedData: number; controls: Control[];
}

export interface DimSlider { axis: number; label: string; step: number; steps: number; point: number; thickness: number; unit: string }
export type PlayMode = 'loop' | 'once' | 'back_and_forth';

export interface ViewerState {
  ndisplay: 2 | 3;
  grid: { enabled: boolean; stride: number; shape: [number, number]; spacing: number };
  camera: { zoom: number; angles: [number, number, number]; perspective: number };
  overlays: Record<string, boolean>;
  axes: string[];
  cursor: string;
  playing: { axis: number; fps: number; mode: PlayMode } | null;
  sliders: DimSlider[];
  layers: Layer[];
  active: ActiveLayer | null;
}

export interface Shortcut { name: string; description: string; layer: string | null; keys: string[][] }
export interface Histogram { low: number; high: number; heights: number[] }
export interface FolderEntry { name: string; path: string; size: number | null; isFolder: boolean; canOpen: boolean }
export interface Folder { path: string; parent: string | null; file: string | null; entries: FolderEntry[] }
export interface Confirmation { message: string; name: string; arguments: Record<string, unknown> }

export interface Store {
  viewer: ViewerState | null;
  catalog: { colormaps: Colormap[]; shortcuts: Shortcut[]; overlays: { name: string; label: string }[] };
  thumbnails: Record<string, string>;
  details: { layer: string; facts: [string, string][]; histogram: Histogram | null } | null;
  status: { layer: string; text: string };
  stats: { frames: number; bytes: number };
  folder: Folder | null;
  confirmation: Confirmation | null;
  /** Why there's no picture, if there isn't. */
  problem: { title: string; text: string; canReload: boolean } | null;
  isConnected: boolean;
}

let store: Store = {
  viewer: null,
  catalog: { colormaps: [], shortcuts: [], overlays: [] },
  thumbnails: {},
  details: null,
  status: { layer: '', text: '' },
  stats: { frames: 0, bytes: 0 },
  folder: null,
  confirmation: null,
  problem: null,
  isConnected: false,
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
