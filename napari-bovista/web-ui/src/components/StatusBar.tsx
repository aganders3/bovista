import { formatBytes } from '@/lib/utils';
import { useStore } from '@/store';

export function StatusBar() {
  const { layer, text } = useStore((s) => s.status);
  const { frames, bytes } = useStore((s) => s.stats);
  const zoom = useStore((s) => s.viewer?.camera.zoom);
  return (
    <footer className="bg-panel text-muted-foreground flex h-6 items-center gap-4 border-t px-3 text-xs tabular-nums">
      <span className="min-w-0 flex-1 truncate" aria-label="Under the mouse">
        {layer && <span className="text-foreground mr-2">{layer}</span>}
        {text}
      </span>
      {frames > 0 && <span title="Frames drawn, and what was received for them">{frames} fps, {formatBytes(bytes)}/s</span>}
      {zoom !== undefined && <span title="Screen pixels per unit">{Number(zoom.toPrecision(3))}×</span>}
    </footer>
  );
}
