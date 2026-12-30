import {
  ArrowDown, ArrowUp, CircleDot, Eye, EyeOff, Image, Layers, LoaderCircle, MoveUpRight, Plus, Route, Shapes, Tags, Trash2,
  Triangle, type LucideIcon,
} from 'lucide-react';
import { command } from '@/connection';
import { cn } from '@/lib/utils';
import { useStore, type Layer } from '@/store';
import { Button } from './ui/button';
import { IconButton } from './ui/icon-button';
import { Menu, MenuContent, MenuItem, MenuTrigger } from './ui/menu';

const ICONS: Record<string, LucideIcon> = {
  Image, Labels: Tags, Points: CircleDot, Shapes, Surface: Triangle, Vectors: MoveUpRight, Tracks: Route,
};

export function LayerList() {
  const isViewOnly = useStore((s) => s.isViewOnly);
  const layers = useStore((s) => s.viewer?.layers);
  const activeId = useStore((s) => s.viewer?.active?.id);
  if (!layers) return null;
  const active = layers.findIndex((layer) => layer.id === activeId);
  // napari counts from the bottom
  const moveTo = (i: number) => command('move', { layer: layers[active].id, index: layers.length - 1 - i });

  return (
    <section aria-label="Layers" className="flex shrink-0 flex-col border-b wide:max-h-[45%] wide:min-h-32">
      <div className="flex h-9 items-center gap-0.5 pr-1.5 pl-3 pointer-coarse:h-11">
        <h2 className="flex-1 font-semibold">Layers</h2>
        {!isViewOnly && (
          <>
            <IconButton size="tiny" text="Move up" disabled={active < 1} onClick={() => moveTo(active - 1)}><ArrowUp /></IconButton>
            <IconButton
              size="tiny" text="Move down" disabled={active < 0 || active === layers.length - 1} onClick={() => moveTo(active + 1)}
            >
              <ArrowDown />
            </IconButton>
            <IconButton size="tiny" text="Delete" disabled={!layers.some((l) => l.selected)} onClick={() => command('remove')}>
              <Trash2 />
            </IconButton>
            <Menu>
              <MenuTrigger asChild><Button size="tiny" aria-label="New layer"><Plus /></Button></MenuTrigger>
              <MenuContent>
                <MenuItem icon={<Tags />} onSelect={() => command('new_layer', { kind: 'labels' })}>New labels</MenuItem>
                <MenuItem icon={<CircleDot />} onSelect={() => command('new_layer', { kind: 'points' })}>New points</MenuItem>
                <MenuItem icon={<Shapes />} onSelect={() => command('new_layer', { kind: 'shapes' })}>New shapes</MenuItem>
              </MenuContent>
            </Menu>
          </>
        )}
      </div>
      <div className="scroll px-1.5 pb-1.5 wide:flex-1 wide:overflow-y-auto">
        {layers.map((layer) => <Row key={layer.id} layer={layer} />)}
      </div>
    </section>
  );
}

function Row({ layer }: { layer: Layer }) {
  const thumbnail = useStore((s) => s.thumbnails[layer.id]);
  const isViewOnly = useStore((s) => s.isViewOnly);
  const Icon = ICONS[layer.type] ?? Layers;
  return (
    <div className={cn('hover:bg-accent/60 flex h-9 items-center rounded-md px-1 pointer-coarse:h-11', layer.selected && 'bg-selected hover:bg-selected')}>
      <button
        type="button" disabled={isViewOnly} aria-pressed={layer.selected} title={layer.name} onClick={() => command('select', { layer: layer.id })}
        className="flex h-full min-w-0 flex-1 items-center gap-2 rounded-md text-left"
      >
        <span className="size-7 shrink-0 overflow-hidden rounded-sm border bg-black">
          {thumbnail && <img src={thumbnail} alt="" className={cn('size-full', !layer.visible && 'opacity-40')} />}
        </span>
        <span className={cn('min-w-0 flex-1 truncate', !layer.visible && 'text-muted-foreground')}>{layer.name}</span>
        {!layer.loaded && <LoaderCircle aria-label="Loading" className="text-muted-foreground size-3.5 animate-spin" />}
        <Icon aria-label={layer.type} className="text-muted-foreground mr-2 size-3.5 shrink-0" />
      </button>
      <Button
        size="tiny" disabled={isViewOnly} aria-label={`${layer.visible ? 'Hide' : 'Show'} ${layer.name}`}
        className={cn('hover:bg-foreground/10', layer.visible && 'text-muted-foreground')}
        onClick={() => command('visible', { layer: layer.id, value: !layer.visible })}
      >
        {layer.visible ? <Eye /> : <EyeOff />}
      </Button>
    </div>
  );
}
