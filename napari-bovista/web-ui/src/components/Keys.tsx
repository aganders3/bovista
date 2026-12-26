import { useStore } from '@/store';
import { cn, isMac } from '@/lib/utils';

const SYMBOLS: Record<string, string> = {
  Mod: isMac ? '⌘' : 'Ctrl', Shift: isMac ? '⇧' : 'Shift', Alt: isMac ? '⌥' : 'Alt', Meta: isMac ? '⌃' : 'Win',
  Left: '←', Right: '→', Up: '↑', Down: '↓', Backspace: '⌫', Delete: 'Del', Escape: 'Esc',
};

export function Keys({ keys, className }: { keys: string[]; className?: string }) {
  return (
    <span className={cn('text-[11px] tracking-wide opacity-60', className)}>
      {keys.map((key) => SYMBOLS[key] ?? key).join(isMac ? '' : '+')}
    </span>
  );
}

/** The first shortcut for one of napari's actions. */
export function ShortcutFor({ action, className }: { action: string; className?: string }) {
  const keys = useStore((s) => s.catalog.shortcuts.find((shortcut) => shortcut.name === action)?.keys[0]);
  return keys ? <Keys keys={keys} className={className} /> : null;
}
