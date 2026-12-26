import {
  Box, ChevronDown, Download, FolderOpen, Grid2x2, Keyboard, Maximize, Moon, Save, Settings2, Square, Sun, Upload,
} from 'lucide-react';
import { useRef, useState } from 'react';
import { command, openFiles, savePicture } from '@/connection';
import { useStore } from '@/store';
import { ShortcutFor } from './Keys';
import { Button } from './ui/button';
import { NumberInput, Slider, Switch, useDraft } from './ui/inputs';
import { Menu, MenuCheckbox, MenuContent, MenuItem, MenuLabel, MenuSeparator, MenuTrigger } from './ui/menu';
import { Popover, PopoverContent, PopoverTrigger } from './ui/popover';
import { Tooltip } from './ui/tooltip';

export type DialogName = 'open' | 'save' | 'shortcuts';

export function TopBar({ onDialog }: { onDialog: (name: DialogName) => void }) {
  const viewer = useStore((s) => s.viewer);
  const picker = useRef<HTMLInputElement>(null);
  const [isDark, setIsDark] = useState(() => document.documentElement.classList.contains('dark'));
  const changeTheme = () => {
    document.documentElement.classList.toggle('dark', !isDark);
    localStorage.setItem('theme', isDark ? 'light' : 'dark');
    setIsDark(!isDark);
  };
  return (
    <header className="bg-panel flex h-11 items-center gap-1 border-b px-2">
      <span className="px-2 text-[15px] font-semibold tracking-tight">napari</span>
      <input
        ref={picker} type="file" multiple hidden
        onChange={(event) => {
          openFiles([...event.target.files!]);
          event.target.value = '';
        }}
      />
      <Menu>
        <MenuTrigger asChild><Button size="small">File</Button></MenuTrigger>
        <MenuContent>
          <MenuItem icon={<FolderOpen />} onSelect={() => onDialog('open')}>Open…</MenuItem>
          <MenuItem icon={<Upload />} onSelect={() => picker.current!.click()}>Open from this computer…</MenuItem>
          <MenuSeparator />
          <MenuItem icon={<Save />} disabled={!viewer?.layers.length} onSelect={() => onDialog('save')}>Save layers…</MenuItem>
          <MenuItem icon={<Download />} onSelect={savePicture}>Download picture</MenuItem>
        </MenuContent>
      </Menu>
      {viewer && <ViewMenu />}
      {viewer && (
        <>
          <span className="bg-border mx-1.5 h-5 w-px" />
          <div className="bg-muted mr-1 flex rounded-md p-0.5" role="group" aria-label="Dimensions">
            {([2, 3] as const).map((n) => (
              <Tooltip key={n} text={`Show in ${n}D`} keys={<ShortcutFor action="toggle_ndisplay" />}>
                <button
                  type="button" aria-pressed={viewer.ndisplay === n}
                  onClick={() => viewer.ndisplay !== n && command('ndisplay', { value: n })}
                  className="text-muted-foreground aria-pressed:bg-panel aria-pressed:text-foreground dark:aria-pressed:bg-input flex h-7 items-center gap-1.5 rounded-[5px] px-2.5 aria-pressed:shadow-sm"
                >
                  {n === 2 ? <Square className="size-3.5" /> : <Box className="size-3.5" />}
                  {n}D
                </button>
              </Tooltip>
            ))}
          </div>
          <Tooltip text="Fit everything in view" keys={<ShortcutFor action="reset_view" />}>
            <Button size="icon" aria-label="Fit everything in view" onClick={() => command('home')}><Maximize /></Button>
          </Tooltip>
          <GridControls />
          {viewer.ndisplay === 3 && <CameraControls />}
        </>
      )}
      <div className="flex-1" />
      <Tooltip text="Keyboard shortcuts">
        <Button size="icon" aria-label="Keyboard shortcuts" onClick={() => onDialog('shortcuts')}><Keyboard /></Button>
      </Tooltip>
      <Tooltip text={isDark ? 'Light theme' : 'Dark theme'}>
        <Button size="icon" aria-label={isDark ? 'Light theme' : 'Dark theme'} onClick={changeTheme}>
          {isDark ? <Sun /> : <Moon />}
        </Button>
      </Tooltip>
    </header>
  );
}

function ViewMenu() {
  const viewer = useStore((s) => s.viewer!);
  const overlays = useStore((s) => s.catalog.overlays);
  return (
    <Menu>
      <MenuTrigger asChild><Button size="small">View</Button></MenuTrigger>
      <MenuContent>
        <MenuItem keys={<ShortcutFor action="reset_view" />} onSelect={() => command('home')}>Fit everything</MenuItem>
        <MenuItem keys={<ShortcutFor action="roll_axes" />} onSelect={() => command('roll_axes')}>Change the axes shown</MenuItem>
        <MenuItem keys={<ShortcutFor action="transpose_axes" />} onSelect={() => command('transpose_axes')}>Swap the axes</MenuItem>
        {viewer.ndisplay === 3 && (
          <>
            <MenuSeparator />
            {viewer.axes.map((axis, i) => (
              <MenuItem key={i} onSelect={() => command('look_along', { axis: i })}>Look along {axis.replace(/^Axis/, 'axis')}</MenuItem>
            ))}
          </>
        )}
        <MenuSeparator />
        <MenuLabel>Show</MenuLabel>
        {overlays.map(({ name, label }) => (
          <MenuCheckbox
            key={name} checked={viewer.overlays[name] ?? false}
            onCheckedChange={(visible) => command('overlay', { name, visible })}
          >
            {label}
          </MenuCheckbox>
        ))}
      </MenuContent>
    </Menu>
  );
}

function GridControls() {
  const grid = useStore((s) => s.viewer!.grid);
  const size = (value: number, onChange: (value: number) => void, label: string) => (
    <NumberInput
      aria-label={label} min={0} value={Math.max(value, 0)} placeholder="auto" className="w-14"
      onChange={(n) => onChange(Math.round(n) || -1)}
    />
  );
  return (
    <div className="flex">
      <Tooltip text="Show layers side by side" keys={<ShortcutFor action="toggle_grid" />}>
        <Button
          size="icon" aria-label="Grid" aria-pressed={grid.enabled} className="rounded-r-none"
          onClick={() => command('grid', { enabled: !grid.enabled })}
        >
          <Grid2x2 />
        </Button>
      </Tooltip>
      <Popover>
        <PopoverTrigger asChild>
          <Button size="icon" aria-label="Grid settings" className="w-4 rounded-l-none [&_svg]:size-3"><ChevronDown /></Button>
        </PopoverTrigger>
        <PopoverContent align="start" className="grid gap-2.5">
          <Row label="Rows">{size(grid.shape[0], (n) => command('grid', { shape: [n, grid.shape[1]] }), 'Rows')}</Row>
          <Row label="Columns">{size(grid.shape[1], (n) => command('grid', { shape: [grid.shape[0], n] }), 'Columns')}</Row>
          <Row label="Layers per cell">
            <NumberInput
              aria-label="Layers per cell" className="w-14" min={-50} max={50} value={grid.stride}
              onChange={(stride) => command('grid', { stride: Math.round(stride) || 1 })}
            />
          </Row>
          <Row label="Space between">
            <NumberInput
              aria-label="Space between" className="w-14" min={0} max={1500} step={0.05} value={grid.spacing}
              onChange={(spacing) => command('grid', { spacing })}
            />
          </Row>
          <p className="text-muted-foreground text-xs">0 rows or columns picks what fits. Space above 1 is in pixels.</p>
        </PopoverContent>
      </Popover>
    </div>
  );
}

function CameraControls() {
  const camera = useStore((s) => s.viewer!.camera);
  const [perspective, setPerspective] = useDraft(camera.perspective, (value) => command('camera', { perspective: value }));
  return (
    <Popover>
      <Tooltip text="Camera">
        <PopoverTrigger asChild><Button size="icon" aria-label="Camera"><Settings2 /></Button></PopoverTrigger>
      </Tooltip>
      <PopoverContent align="start" className="grid gap-2.5">
        <Row label="Perspective">
          <Switch checked={perspective > 0} aria-label="Perspective" onCheckedChange={(on) => setPerspective(on ? 45 : 0)} />
        </Row>
        <div className="flex items-center gap-2">
          <Slider label="Field of view" min={0} max={90} value={[perspective]} onValueChange={([v]) => setPerspective(v)} />
          <span className="w-9 text-right tabular-nums">{Math.round(perspective)}°</span>
        </div>
        <Row label="Angles">
          <div className="flex gap-1">
            {camera.angles.map((angle, i) => (
              <NumberInput
                key={i} aria-label={`Angle ${i + 1}`} className="w-13" step={0.1} value={angle}
                onChange={(value) => command('camera', { angles: camera.angles.with(i, value) })}
              />
            ))}
          </div>
        </Row>
      </PopoverContent>
    </Popover>
  );
}

export function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return <div className="flex min-h-7 items-center justify-between gap-3"><span>{label}</span>{children}</div>;
}
