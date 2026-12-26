import {
  Brush, Circle, CirclePlus, Eraser, Hand, Hexagon, Lasso, Minus, MousePointer2, PaintBucket, Pipette, Redo2, Scaling,
  Shapes, Spline, SplinePointer, Square, Trash2, Undo2, Waypoints, BadgePlus, BadgeMinus, type LucideIcon,
} from 'lucide-react';
import { command } from '@/connection';
import { useStore } from '@/store';
import { ShortcutFor } from './Keys';
import { Button } from './ui/button';
import { Tooltip } from './ui/tooltip';

/** Icon, text, and what napari calls the action, for its shortcut. */
const MODES: Record<string, [LucideIcon, string, string]> = {
  pan_zoom: [Hand, 'Move the view', '{type}_pan_zoom_mode'],
  transform: [Scaling, 'Move, turn or scale the layer', '{type}_transform_mode'],
  pick: [Pipette, 'Pick a label', 'labels_picker_mode'],
  paint: [Brush, 'Paint', 'labels_paint_mode'],
  polygon: [Hexagon, 'Paint a polygon', 'labels_polygon_mode'],
  fill: [PaintBucket, 'Fill', 'labels_fill_mode'],
  erase: [Eraser, 'Erase', 'labels_erase_mode'],
  add: [CirclePlus, 'Add points', 'points_add_mode'],
  select: [MousePointer2, 'Select', '{select}'],
  direct: [SplinePointer, 'Move corners', 'direct_mode'],
  add_rectangle: [Square, 'Add rectangles', 'add_rectangle_mode'],
  add_ellipse: [Circle, 'Add ellipses', 'add_ellipse_mode'],
  add_line: [Minus, 'Add lines', 'add_line_mode'],
  add_polyline: [Waypoints, 'Add connected lines', 'add_polyline_mode'],
  add_path: [Spline, 'Add free paths', 'add_path_mode'],
  add_polygon: [Hexagon, 'Add polygons', 'add_polygon_mode'],
  add_polygon_lasso: [Lasso, 'Draw polygons', 'add_polygon_lasso_mode'],
  vertex_insert: [BadgePlus, 'Add corners', 'vertex_insert_mode'],
  vertex_remove: [BadgeMinus, 'Remove corners', 'vertex_remove_mode'],
};
const ORDER = Object.keys(MODES);

/** What the mouse does, for the active layer. */
export function ToolStrip() {
  const active = useStore((s) => s.viewer?.active);
  const type = useStore((s) => s.viewer?.layers.find((l) => l.active)?.type.toLowerCase());
  if (!active || !type) return null;
  const modes = active.modes.toSorted((a, b) => ORDER.indexOf(a) - ORDER.indexOf(b));
  const act = (name: string) => command(name, { layer: active.id });
  return (
    <div
      role="toolbar" aria-label="Tools" aria-orientation="vertical"
      className="bg-panel/95 absolute top-3 left-3 flex max-h-[calc(100%-1.5rem)] flex-col flex-wrap gap-0.5 rounded-lg border p-1 shadow-md"
    >
      {modes.map((mode) => {
        const [Icon, text, action] = MODES[mode] ?? [Shapes, mode, ''];
        const name = action.replace('{type}', type).replace('{select}', type === 'points' ? 'points_select_mode' : 'select_mode');
        return (
          <Tooltip key={mode} text={text} side="right" keys={<ShortcutFor action={`activate_${name}`} />}>
            <Button
              size="icon" aria-label={text} aria-pressed={mode === active.mode}
              className="aria-pressed:bg-primary aria-pressed:text-primary-foreground"
              onClick={() => command('mode', { layer: active.id, value: mode })}
            >
              <Icon />
            </Button>
          </Tooltip>
        );
      })}
      {active.canUndo !== null && (
        <>
          <Divider />
          <Tooltip text="Undo" side="right">
            <Button size="icon" aria-label="Undo" disabled={!active.canUndo} onClick={() => act('undo')}><Undo2 /></Button>
          </Tooltip>
          <Tooltip text="Redo" side="right">
            <Button size="icon" aria-label="Redo" disabled={!active.canRedo} onClick={() => act('redo')}><Redo2 /></Button>
          </Tooltip>
        </>
      )}
      {active.selectedData > 0 && (
        <>
          <Divider />
          <Tooltip text={`Delete the ${active.selectedData} selected`} side="right">
            <Button size="icon" aria-label="Delete selected" onClick={() => act('delete_selected_data')}><Trash2 /></Button>
          </Tooltip>
        </>
      )}
    </div>
  );
}

const Divider = () => <span className="bg-border mx-1 my-0.5 h-px" />;
