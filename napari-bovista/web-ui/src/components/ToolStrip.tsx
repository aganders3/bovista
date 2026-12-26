import {
  Brush, Circle, CirclePlus, Eraser, Hand, Hexagon, Lasso, Minus, MousePointer2, PaintBucket, Pipette, Redo2, Scaling,
  Shapes, Spline, SplinePointer, Square, Trash2, Undo2, Waypoints, BadgePlus, BadgeMinus, type LucideIcon,
} from 'lucide-react';
import { command } from '@/connection';
import { useStore } from '@/store';
import { IconButton } from './ui/icon-button';

const MODES: Record<string, [LucideIcon, string]> = {
  pan_zoom: [Hand, 'Move the view'],
  transform: [Scaling, 'Move, turn or scale the layer'],
  pick: [Pipette, 'Pick a label'],
  paint: [Brush, 'Paint'],
  polygon: [Hexagon, 'Paint a polygon'],
  fill: [PaintBucket, 'Fill'],
  erase: [Eraser, 'Erase'],
  add: [CirclePlus, 'Add points'],
  select: [MousePointer2, 'Select'],
  direct: [SplinePointer, 'Move corners'],
  add_rectangle: [Square, 'Add rectangles'],
  add_ellipse: [Circle, 'Add ellipses'],
  add_line: [Minus, 'Add lines'],
  add_polyline: [Waypoints, 'Add connected lines'],
  add_path: [Spline, 'Add free paths'],
  add_polygon: [Hexagon, 'Add polygons'],
  add_polygon_lasso: [Lasso, 'Draw polygons'],
  vertex_insert: [BadgePlus, 'Add corners'],
  vertex_remove: [BadgeMinus, 'Remove corners'],
};
const ORDER = Object.keys(MODES);

/** What the mouse does, for the active layer. */
export function ToolStrip() {
  const active = useStore((s) => s.viewer?.active);
  if (!active) return null;
  const modes = active.modes.toSorted((a, b) => ORDER.indexOf(a) - ORDER.indexOf(b));
  const act = (name: string) => command(name, { layer: active.id });
  return (
    <div
      role="toolbar" aria-label="Tools"
      className="bg-panel/95 absolute top-2 left-2 flex max-h-[calc(100%-1rem)] max-w-[calc(100%-1rem)] gap-0.5 overflow-auto rounded-lg [scrollbar-width:none] wide:flex-col border p-1 shadow-md"
    >
      {modes.map((mode) => {
        const [Icon, text] = MODES[mode] ?? [Shapes, mode];
        return (
          <IconButton
            key={mode} text={text} side="right"
            aria-pressed={mode === active.mode} className="aria-pressed:bg-primary aria-pressed:text-primary-foreground"
            onClick={() => command('mode', { layer: active.id, value: mode })}
          >
            <Icon />
          </IconButton>
        );
      })}
      {active.canUndo !== null && (
        <>
          <Divider />
          <IconButton text="Undo" side="right" disabled={!active.canUndo} onClick={() => act('undo')}><Undo2 /></IconButton>
          <IconButton text="Redo" side="right" disabled={!active.canRedo} onClick={() => act('redo')}><Redo2 /></IconButton>
        </>
      )}
      {active.selectedData > 0 && (
        <>
          <Divider />
          <IconButton
            text={`Delete the ${active.selectedData} selected`} aria-label="Delete selected" side="right"
            onClick={() => act('delete_selected_data')}
          >
            <Trash2 />
          </IconButton>
        </>
      )}
    </div>
  );
}

const Divider = () => <span className="bg-border w-px shrink-0 wide:h-px wide:w-auto" />;
