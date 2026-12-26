import {
  ChevronDown, Copy, Eye, EyeOff, Focus, Image, Layers, LoaderCircle, MoveUpRight, PenLine, Plus, Route, Scissors, Shapes, Sigma,
  Tags, Trash2, Triangle, CircleDot, type LucideIcon,
} from 'lucide-react';
import { useState, type DragEvent, type MouseEvent } from 'react';
import { command } from '@/connection';
import { cn } from '@/lib/utils';
import { useStore, type Layer } from '@/store';
import { ShortcutFor } from './Keys';
import { Button } from './ui/button';
import {
  ContextMenu, ContextMenuContent, ContextMenuItem, ContextMenuSeparator, ContextMenuSub, ContextMenuTrigger, Menu,
  MenuContent, MenuItem, MenuTrigger,
} from './ui/menu';
import { Tooltip } from './ui/tooltip';

const ICONS: Record<string, LucideIcon> = {
  Image, Labels: Tags, Points: CircleDot, Shapes, Surface: Triangle, Vectors: MoveUpRight, Tracks: Route,
};

export function LayerList() {
  const layers = useStore((s) => s.viewer?.layers);
  const [dragged, setDragged] = useState<string>();
  const [gap, setGap] = useState<number>(); // above the layer with this index
  const [renamed, setRenamed] = useState<string>();
  if (!layers) return null;
  const selected = layers.filter((l) => l.selected).map((l) => l.id);

  const click = (event: MouseEvent, layer: Layer) => {
    if (event.metaKey || event.ctrlKey) {
      command('select', { layers: layer.selected ? selected.filter((id) => id !== layer.id) : [...selected, layer.id] });
    } else if (event.shiftKey) {
      const from = Math.max(layers.findIndex((l) => l.active || l.selected), 0);
      const [a, b] = [from, layers.indexOf(layer)].sort((x, y) => x - y);
      command('select', { layers: layers.slice(a, b + 1).map((l) => l.id) });
    } else {
      command('select', { layers: [layer.id], active: layer.id });
    }
  };
  const drop = () => {
    if (dragged !== undefined && gap !== undefined) {
      const from = layers.findIndex((l) => l.id === dragged);
      const to = gap > from ? gap - 1 : gap;
      command('move', { layer: dragged, index: layers.length - 1 - to }); // napari counts from the bottom
    }
    setDragged(undefined);
    setGap(undefined);
  };
  const dragOver = (event: DragEvent<HTMLElement>, index: number) => {
    if (dragged === undefined) return;
    event.preventDefault();
    const box = event.currentTarget.getBoundingClientRect();
    setGap(event.clientY < box.top + box.height / 2 ? index : index + 1);
  };

  return (
    <section aria-label="Layers" className="flex max-h-[45%] min-h-32 shrink-0 flex-col border-b">
      <div className="flex h-9 items-center gap-0.5 pr-1.5 pl-3">
        <h2 className="flex-1 font-semibold">Layers</h2>
        <Tooltip text="Delete selected layers" keys={<ShortcutFor action="delete_selected_layers" />}>
          <Button size="tiny" aria-label="Delete selected layers" disabled={!selected.length} onClick={() => command('remove')}>
            <Trash2 />
          </Button>
        </Tooltip>
        <Menu>
          <MenuTrigger asChild>
            <Button size="tiny" aria-label="New layer" className="w-auto px-1"><Plus /><ChevronDown className="size-3!" /></Button>
          </MenuTrigger>
          <MenuContent>
            <MenuItem icon={<Tags />} onSelect={() => command('new_layer', { kind: 'labels' })}>New labels</MenuItem>
            <MenuItem icon={<CircleDot />} onSelect={() => command('new_layer', { kind: 'points' })}>New points</MenuItem>
            <MenuItem icon={<Shapes />} onSelect={() => command('new_layer', { kind: 'shapes' })}>New shapes</MenuItem>
          </MenuContent>
        </Menu>
      </div>
      <div
        role="listbox" aria-multiselectable aria-label="Layers, top first" className="scroll relative flex-1 overflow-y-auto px-1.5 pb-1.5"
        onDrop={(event) => { event.preventDefault(); drop(); }}
      >
        {layers.length === 0 && <p className="text-muted-foreground px-1.5 py-2">Open a file, or add a layer.</p>}
        {layers.map((layer, i) => (
          <ContextMenu key={layer.id} onOpenChange={(open) => open && !layer.selected && command('select', { layers: [layer.id], active: layer.id })}>
            <ContextMenuTrigger asChild>
              <div
                role="option" tabIndex={0} aria-selected={layer.selected} draggable={renamed !== layer.id}
                onClick={(event) => click(event, layer)}
                onKeyDown={(event) => {
                  if (event.target !== event.currentTarget) return;
                  if (event.key === 'Enter' || event.key === ' ') command('select', { layers: [layer.id], active: layer.id });
                  if (event.key === 'F2') setRenamed(layer.id);
                  if (event.key === 'Delete' || event.key === 'Backspace') command('remove');
                  const next = { ArrowDown: 1, ArrowUp: -1 }[event.key];
                  if (next) {
                    event.preventDefault();
                    (event.currentTarget.parentElement!.querySelectorAll('[role=option]')[i + next] as HTMLElement)?.focus();
                  }
                }}
                onDragStart={(event) => {
                  event.dataTransfer.effectAllowed = 'move';
                  event.dataTransfer.setData('text/plain', layer.name);
                  setDragged(layer.id);
                }}
                onDragOver={(event) => dragOver(event, i)}
                onDragEnd={() => { setDragged(undefined); setGap(undefined); }}
                className={cn(
                  'group hover:bg-accent/60 relative flex h-9 items-center gap-2 rounded-md pr-1 pl-1 select-none',
                  layer.selected && 'bg-selected hover:bg-selected', dragged === layer.id && 'opacity-40',
                )}
              >
                {gap === i && <DropLine className="-top-px" />}
                {gap === layers.length && i === layers.length - 1 && <DropLine className="-bottom-px" />}
                <Row layer={layer} isRenamed={renamed === layer.id} onRename={(on) => setRenamed(on ? layer.id : undefined)} />
              </div>
            </ContextMenuTrigger>
            <LayerMenu layer={layer} index={layers.length - 1 - i} onRename={() => setTimeout(() => setRenamed(layer.id), 200)} />
          </ContextMenu>
        ))}
      </div>
    </section>
  );
}

const DropLine = ({ className }: { className: string }) => (
  <span className={cn('bg-primary pointer-events-none absolute inset-x-0 h-0.5 rounded-full', className)} />
);

function Row({ layer, isRenamed, onRename }: { layer: Layer; isRenamed: boolean; onRename: (on: boolean) => void }) {
  const thumbnail = useStore((s) => s.thumbnails[layer.id]);
  const Icon = ICONS[layer.type] ?? Layers;
  const rename = (name: string) => {
    onRename(false);
    if (name.trim() && name !== layer.name) command('rename', { layer: layer.id, name });
  };
  return (
    <>
      <span className="grid size-7 shrink-0 place-items-center overflow-hidden rounded-sm border bg-black">
        {thumbnail && <img src={thumbnail} alt="" draggable={false} className={cn('size-full', !layer.visible && 'opacity-40')} />}
      </span>
      {isRenamed ? (
        <input
          autoFocus defaultValue={layer.name} aria-label="Name" onFocus={(event) => event.target.select()}
          onClick={(event) => event.stopPropagation()} onBlur={(event) => rename(event.target.value)}
          onKeyDown={(event) => {
            event.stopPropagation();
            if (event.key === 'Enter') event.currentTarget.blur();
            if (event.key === 'Escape') onRename(false);
          }}
          className="border-ring bg-background h-6 min-w-0 flex-1 rounded-sm border px-1 outline-none"
        />
      ) : (
        <span
          title={layer.name} onDoubleClick={() => onRename(true)}
          className={cn('min-w-0 flex-1 truncate', !layer.visible && 'text-muted-foreground')}
        >
          {layer.name}
        </span>
      )}
      {!layer.loaded && <LoaderCircle aria-label="Loading" className="text-muted-foreground size-3.5 animate-spin" />}
      <Icon aria-label={layer.type} className="text-muted-foreground size-3.5 shrink-0" />
      <Button
        size="tiny" aria-label={layer.visible ? 'Hide' : 'Show'} title={layer.visible ? 'Hide' : 'Show'}
        className={cn('hover:bg-foreground/10', layer.visible ? 'text-muted-foreground' : 'text-foreground')}
        onClick={(event) => {
          event.stopPropagation();
          if (event.altKey) command('show_only', { layer: layer.id });
          else command('visible', { layer: layer.id, value: !layer.visible });
        }}
        onDoubleClick={(event) => event.stopPropagation()}
      >
        {layer.visible ? <Eye /> : <EyeOff />}
      </Button>
    </>
  );
}

function LayerMenu({ layer, index, onRename }: { layer: Layer; index: number; onRename: () => void }) {
  const count = useStore((s) => s.viewer!.layers.length);
  const isPixels = layer.type === 'Image' || layer.type === 'Labels';
  const move = (to: number) => command('move', { layer: layer.id, index: to });
  return (
    <ContextMenuContent>
      <ContextMenuItem icon={<Focus />} onSelect={() => command('fit', { layer: layer.id })}>Fit in view</ContextMenuItem>
      <ContextMenuItem icon={<Eye />} onSelect={() => command('show_only', { layer: layer.id })}>Show only this</ContextMenuItem>
      <ContextMenuItem onSelect={() => command('show_all')}>Show all</ContextMenuItem>
      <ContextMenuSeparator />
      <ContextMenuItem icon={<PenLine />} onSelect={onRename}>Rename</ContextMenuItem>
      <ContextMenuItem icon={<Copy />} onSelect={() => command('duplicate')}>Duplicate</ContextMenuItem>
      <ContextMenuItem disabled={index === count - 1} onSelect={() => move(index + 1)}>Move up</ContextMenuItem>
      <ContextMenuItem disabled={index === 0} onSelect={() => move(index - 1)}>Move down</ContextMenuItem>
      {isPixels && (
        <>
          <ContextMenuSeparator />
          {layer.type === 'Image' && (
            <ContextMenuItem icon={<Tags />} onSelect={() => command('convert', { to: 'labels' })}>Convert to labels</ContextMenuItem>
          )}
          {layer.type === 'Labels' && (
            <ContextMenuItem icon={<Image />} onSelect={() => command('convert', { to: 'image' })}>Convert to image</ContextMenuItem>
          )}
          {layer.type === 'Image' && (
            <ContextMenuItem icon={<Scissors />} onSelect={() => command('split')}>Split into layers</ContextMenuItem>
          )}
          <ContextMenuSub label="Project" icon={<Sigma />}>
            {([['max', 'Maximum'], ['mean', 'Mean'], ['min', 'Minimum'], ['sum', 'Sum'], ['std', 'Standard deviation']]).map(([mode, label]) => (
              <ContextMenuItem key={mode} onSelect={() => command('project', { mode })}>{label}</ContextMenuItem>
            ))}
          </ContextMenuSub>
        </>
      )}
      <ContextMenuSeparator />
      <ContextMenuItem icon={<Trash2 />} destructive onSelect={() => command('remove')}>Delete</ContextMenuItem>
    </ContextMenuContent>
  );
}
