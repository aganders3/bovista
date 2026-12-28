import { Box, Grid2x2, Maximize, SlidersHorizontal, Square, SquareTerminal } from 'lucide-react';
import { changeRender, command } from '@/connection';
import { useStore } from '@/store';
import { Button } from './ui/button';
import { IconButton } from './ui/icon-button';
import { Menu, MenuCheckbox, MenuContent, MenuItem, MenuLabel, MenuSeparator, MenuTrigger } from './ui/menu';

export function TopBar({ isPanelOpen, onPanel, isConsoleOpen, onConsole }: {
  isPanelOpen: boolean; onPanel: (isOpen: boolean) => void;
  isConsoleOpen: boolean; onConsole: (isOpen: boolean) => void;
}) {
  const hasConsole = useStore((s) => s.console !== null);
  const ndisplay = useStore((s) => s.viewer?.ndisplay);
  const grid = useStore((s) => s.viewer?.grid);
  return (
    <header className="bg-panel flex h-11 items-center gap-0.5 border-b px-1.5 wide:gap-1 wide:px-2 pointer-coarse:h-12">
      <IconButton text="Layers and settings" aria-pressed={isPanelOpen} onClick={() => onPanel(!isPanelOpen)}>
        <SlidersHorizontal />
      </IconButton>
      <span className="hidden px-2 text-[15px] font-semibold tracking-tight wide:block">napari</span>
      {ndisplay && (
        <>
          <ViewMenu />
          <div className="bg-muted mx-1 flex rounded-md p-0.5" role="group" aria-label="Dimensions">
            {([2, 3] as const).map((n) => (
              <button
                key={n} type="button" aria-pressed={ndisplay === n}
                onClick={() => ndisplay !== n && command('ndisplay', { value: n })}
                className="text-muted-foreground aria-pressed:bg-panel aria-pressed:text-foreground dark:aria-pressed:bg-input flex h-7 items-center gap-1.5 rounded-[5px] px-2.5 aria-pressed:shadow-sm pointer-coarse:h-9"
              >
                {n === 2 ? <Square className="size-3.5" /> : <Box className="size-3.5" />}
                {n}D
              </button>
            ))}
          </div>
          <IconButton text="Fit everything in view" onClick={() => command('home')}><Maximize /></IconButton>
          <IconButton
            text="Show layers side by side" aria-pressed={grid} onClick={() => command('grid', { enabled: !grid })}
            className={hasConsole ? 'max-[359px]:hidden' : ''} // there's no room for both
          >
            <Grid2x2 />
          </IconButton>
          {hasConsole && (
            <IconButton text="Python console" aria-pressed={isConsoleOpen} onClick={() => onConsole(!isConsoleOpen)}>
              <SquareTerminal />
            </IconButton>
          )}
        </>
      )}
    </header>
  );
}

function ViewMenu() {
  const isVisible = useStore((s) => s.viewer!.overlays);
  const overlays = useStore((s) => s.catalog.overlays);
  const current = useStore((s) => s.render);
  const renders = useStore((s) => s.renders);
  return (
    <Menu>
      <MenuTrigger asChild><Button size="small">View</Button></MenuTrigger>
      <MenuContent>
        <MenuItem onSelect={() => command('roll_axes')}>Change the axes shown</MenuItem>
        <MenuSeparator />
        <MenuLabel>Show</MenuLabel>
        {overlays.map(({ name, label }) => (
          <MenuCheckbox
            key={name} checked={isVisible[name] ?? false}
            onCheckedChange={(visible) => command('overlay', { name, visible })}
          >
            {label}
          </MenuCheckbox>
        ))}
        {renders.length > 1 && (
          <>
            <MenuSeparator />
            <MenuLabel>Draw</MenuLabel>
            {renders.map((render) => (
              <MenuCheckbox key={render} checked={render === current} onCheckedChange={() => render !== current && changeRender(render)}>
                {render === 'browser' ? 'In this browser' : 'On the server, as video'}
              </MenuCheckbox>
            ))}
          </>
        )}
      </MenuContent>
    </Menu>
  );
}
