import { useState } from 'react';
import { Box, Eye, FileCode2, Grid2x2, Maximize, SlidersHorizontal, Square, SquareTerminal } from 'lucide-react';
import { changeRender, command, runScript, send } from '@/connection';
import { useStore } from '@/store';
import { Button } from './ui/button';
import { IconButton } from './ui/icon-button';
import { Input } from './ui/inputs';
import { Menu, MenuCheckbox, MenuContent, MenuItem, MenuLabel, MenuSeparator, MenuTrigger } from './ui/menu';
import { Popover, PopoverContent, PopoverTrigger } from './ui/popover';

export function TopBar({ isPanelOpen, onPanel, isConsoleOpen, onConsole }: {
  isPanelOpen: boolean; onPanel: (isOpen: boolean) => void;
  isConsoleOpen: boolean; onConsole: (isOpen: boolean) => void;
}) {
  const hasConsole = useStore((s) => s.console !== null);
  const ndisplay = useStore((s) => s.viewer?.ndisplay);
  const grid = useStore((s) => s.viewer?.grid);
  const isViewOnly = useStore((s) => s.isViewOnly);
  const spectators = useStore((s) => s.viewer?.spectators);
  return (
    <header className="bg-panel flex h-11 items-center gap-0.5 border-b px-1.5 wide:gap-1 wide:px-2 pointer-coarse:h-12">
      <IconButton text="Layers and settings" aria-pressed={isPanelOpen} onClick={() => onPanel(!isPanelOpen)}>
        <SlidersHorizontal />
      </IconButton>
      <span className="hidden px-2 text-[15px] font-semibold tracking-tight wide:block">napari</span>
      {ndisplay && isViewOnly && <SpectatorButtons />}
      {ndisplay && !isViewOnly && (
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
            className={hasConsole ? 'max-[429px]:hidden' : ''} // there's no room for both
          >
            <Grid2x2 />
          </IconButton>
          {hasConsole && <ScriptBox />}
          {hasConsole && (
            <IconButton text="Python console" aria-pressed={isConsoleOpen} onClick={() => onConsole(!isConsoleOpen)}>
              <SquareTerminal />
            </IconButton>
          )}
          {!!spectators && (
            <span className="text-muted-foreground ml-auto flex items-center gap-1.5 px-1 tabular-nums" title="How many are watching with the view-only link">
              <Eye className="size-4" aria-hidden />
              {spectators}<span className="sr-only wide:not-sr-only"> watching</span>
            </span>
          )}
        </>
      )}
    </header>
  );
}

/** For a page that has a camera of its own, and nothing else. */
function SpectatorButtons() {
  const isFollowing = useStore((s) => s.viewer!.following);
  const renders = useStore((s) => s.renders);
  return (
    <>
      {renders.length > 1 && (
        <Menu>
          <MenuTrigger asChild><Button size="small">View</Button></MenuTrigger>
          <MenuContent><DrawChoice /></MenuContent>
        </Menu>
      )}
      <IconButton text="Fit everything in view" onClick={() => send({ type: 'home' })}><Maximize /></IconButton>
      <Button
        size="small" aria-pressed={isFollowing} title="See what the presenter sees, until you move the view yourself"
        onClick={() => send({ type: 'follow' })}
      >
        {isFollowing ? 'Following the presenter' : 'Follow the presenter'}
      </Button>
      <span className="text-muted-foreground ml-auto flex items-center gap-1.5 px-1 whitespace-nowrap"><Eye className="size-4" aria-hidden />View only</span>
    </>
  );
}

function ScriptBox() {
  const { isRunning, error } = useStore((s) => s.script);
  const [url, setUrl] = useState('');
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button size="icon" aria-label="Run a script" title="Run a script"><FileCode2 /></Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-96 max-w-[calc(100vw-16px)]">
        <form
          onSubmit={(event) => {
            event.preventDefault();
            runScript(url.trim());
          }}
        >
          <label htmlFor="script-url" className="font-medium">Run a script from the web</label>
          <p className="text-muted-foreground mt-1 mb-2">
            It runs on napari's computer with full access to it, and its viewer replaces this one.
          </p>
          <div className="flex gap-2">
            <Input
              id="script-url" type="url" required placeholder="https://…/everything.py" value={url}
              disabled={isRunning} onChange={(event) => setUrl(event.target.value)} className="h-8 min-w-0 pointer-coarse:h-10"
            />
            <Button type="submit" variant="primary" disabled={isRunning || !url.trim()}>{isRunning ? 'Running…' : 'Run'}</Button>
          </div>
          {error && <p role="alert" className="text-destructive mt-2 max-h-40 overflow-y-auto break-words whitespace-pre-wrap">{error}</p>}
        </form>
      </PopoverContent>
    </Popover>
  );
}

function ViewMenu() {
  const isVisible = useStore((s) => s.viewer!.overlays);
  const overlays = useStore((s) => s.catalog.overlays);
  const renders = useStore((s) => s.renders);
  const in3D = useStore((s) => s.viewer!.ndisplay === 3);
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
        {in3D && (
          <>
            <MenuSeparator />
            <TransparencyChoice />
          </>
        )}
        {renders.length > 1 && (
          <>
            <MenuSeparator />
            <DrawChoice />
          </>
        )}
      </MenuContent>
    </Menu>
  );
}

const PEELED_LAYERS = [2, 4, 8, 16];

function TransparencyChoice() {
  const { mode, layers } = useStore((s) => s.viewer!.transparency);
  // Python can set any number
  const counts = layers && !PEELED_LAYERS.includes(layers) ? [...PEELED_LAYERS, layers].sort((a, b) => a - b) : PEELED_LAYERS;
  return (
    <>
      <MenuLabel>Blend translucent layers</MenuLabel>
      <MenuCheckbox checked={mode === 'in_order'} onCheckedChange={() => command('transparency', { mode: 'in_order' })}>
        In layer order
      </MenuCheckbox>
      <MenuCheckbox checked={mode === 'weighted'} onCheckedChange={() => command('transparency', { mode: 'weighted' })}>
        Weighted by depth (approximate)
      </MenuCheckbox>
      {counts.map((count) => (
        <MenuCheckbox
          key={count} checked={mode === 'peeled' && layers === count}
          onCheckedChange={() => command('transparency', { mode: 'peeled', layers: count })}
        >
          Sorted, nearest {count} surfaces
        </MenuCheckbox>
      ))}
    </>
  );
}

function DrawChoice() {
  const current = useStore((s) => s.render);
  const renders = useStore((s) => s.renders);
  return (
    <>
      <MenuLabel>Draw</MenuLabel>
      {renders.map((render) => (
        <MenuCheckbox key={render} checked={render === current} onCheckedChange={() => render !== current && changeRender(render)}>
          {render === 'browser' ? 'In this browser' : 'On the server, as video'}
        </MenuCheckbox>
      ))}
    </>
  );
}
