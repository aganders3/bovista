import { ArrowUp, File, Folder as FolderIcon, FolderArchive, Upload } from 'lucide-react';
import { AlertDialog } from 'radix-ui';
import { useEffect, useRef, useState } from 'react';
import { command, openFiles, send } from '@/connection';
import { cn, formatBytes } from '@/lib/utils';
import { setStore, useStore, type FolderEntry } from '@/store';
import { Keys } from './Keys';
import { Button } from './ui/button';
import { Dialog } from './ui/dialog';
import { Input, Switch } from './ui/inputs';

interface Props { onClose: () => void }

/** Files where napari runs, which may be another computer. */
export function OpenDialog({ onClose }: Props) {
  const folder = useStore((s) => s.folder);
  const [chosen, setChosen] = useState<string[]>([]);
  const [path, setPath] = useState<string>();
  const [filter, setFilter] = useState('');
  const picker = useRef<HTMLInputElement>(null);
  const isTyped = useRef(false);
  const go = (to?: string | null) => {
    isTyped.current = false;
    setChosen([]);
    setPath(undefined);
    setFilter('');
    send({ type: 'list_folder', path: to });
  };
  useEffect(() => go(folder?.path), []); // eslint-disable-line

  const open = (paths: string[]) => {
    command('open', { paths });
    onClose();
  };
  // Python finds out whether what's typed is a file, to open, or a folder, to show
  const openTyped = () => {
    isTyped.current = true;
    send({ type: 'list_folder', path: path!.trim() });
  };
  useEffect(() => {
    if (!isTyped.current || !folder) return;
    isTyped.current = false;
    if (folder.file) open([folder.file]);
    else setPath(undefined);
  }, [folder]); // eslint-disable-line
  const click = (event: React.MouseEvent, entry: FolderEntry) => {
    if (!entry.canOpen) go(entry.path);
    else if (event.metaKey || event.ctrlKey) setChosen(chosen.includes(entry.path) ? chosen.filter((p) => p !== entry.path) : [...chosen, entry.path]);
    else setChosen([entry.path]);
  };
  const entries = folder?.entries.filter((entry) => entry.name.toLowerCase().includes(filter.toLowerCase())) ?? [];
  return (
    <Dialog
      open onOpenChange={onClose} title="Open" className="h-[34rem]"
      description="Files on the computer that napari runs on."
    >
      <form
        className="flex gap-1.5"
        onSubmit={(event) => {
          event.preventDefault();
          if (path?.trim()) openTyped();
        }}
      >
        <Button variant="outline" size="icon" className="size-7" aria-label="Folder above" disabled={!folder?.parent} onClick={() => go(folder!.parent)}>
          <ArrowUp />
        </Button>
        <Input aria-label="Path" value={path ?? folder?.path ?? ''} onChange={(event) => setPath(event.target.value)} />
        <Input aria-label="Filter" placeholder="Filter" className="w-28" value={filter} onChange={(event) => setFilter(event.target.value)} />
        <button type="submit" hidden />
      </form>
      <div className="bg-background scroll min-h-0 flex-1 overflow-y-auto rounded-md border p-1">
        {entries.map((entry) => {
          const Icon = !entry.isFolder ? File : entry.canOpen ? FolderArchive : FolderIcon;
          return (
            <button
              key={entry.path} type="button" aria-pressed={chosen.includes(entry.path)}
              onClick={(event) => click(event, entry)} onDoubleClick={() => entry.canOpen && open([entry.path])}
              className="hover:bg-accent aria-pressed:bg-selected flex h-7 w-full items-center gap-2 rounded-sm px-2 text-left"
            >
              <Icon className={cn('size-4 shrink-0', entry.isFolder ? 'text-primary' : 'text-muted-foreground')} />
              <span className="min-w-0 flex-1 truncate">{entry.name}</span>
              {entry.size !== null && <span className="text-muted-foreground tabular-nums">{formatBytes(entry.size)}</span>}
            </button>
          );
        })}
        {folder && !entries.length && <p className="text-muted-foreground p-2">{filter ? 'Nothing here has that name.' : 'This folder is empty.'}</p>}
      </div>
      <div className="flex justify-between">
        <input ref={picker} type="file" multiple hidden onChange={(event) => { openFiles([...event.target.files!]); onClose(); }} />
        <Button variant="outline" onClick={() => picker.current!.click()}><Upload />From this computer…</Button>
        <div className="flex gap-2">
          <Button variant="outline" onClick={onClose}>Cancel</Button>
          <Button
            variant="primary" disabled={!chosen.length && !path?.trim()}
            onClick={() => (path?.trim() ? openTyped() : open(chosen))}
          >
            Open
          </Button>
        </div>
      </div>
    </Dialog>
  );
}

export function SaveDialog({ onClose }: Props) {
  const layers = useStore((s) => s.viewer!.layers);
  const folder = useStore((s) => s.folder?.path);
  const selected = layers.filter((layer) => layer.selected);
  const [onlySelected, setOnlySelected] = useState(selected.length > 0);
  const [path, setPath] = useState<string>();
  useEffect(() => { if (!folder) send({ type: 'list_folder' }); }, [folder]);
  const saved = onlySelected ? selected : layers;
  const isPixels = saved.every((layer) => layer.type === 'Image' || layer.type === 'Labels');
  const single = saved.length === 1 ? saved[0] : undefined;
  const suggestion = `${folder ?? '~'}/${(single?.name ?? 'layers').replace(/[/\\:]/g, '-')}${single ? (isPixels ? '.tif' : '.csv') : ''}`;
  const save = () => {
    command('save', { path: (path ?? suggestion).trim(), only_selected: onlySelected });
    onClose();
  };
  return (
    <Dialog
      open onOpenChange={onClose} title="Save layers"
      description="On the computer that napari runs on. The name's ending sets the format."
    >
      <form className="grid gap-3" onSubmit={(event) => { event.preventDefault(); save(); }}>
        <Input autoFocus aria-label="Path" className="h-8" value={path ?? suggestion} onChange={(event) => setPath(event.target.value)} />
        <label className="flex items-center justify-between">
          Only the selected {selected.length === 1 ? 'layer' : `${selected.length} layers`}
          <Switch checked={onlySelected} disabled={!selected.length} onCheckedChange={setOnlySelected} />
        </label>
        <p className="text-muted-foreground">
          Images and labels go in .tif, points and shapes in .csv. Without an ending, several layers go in a folder.
        </p>
        <div className="flex justify-end gap-2">
          <Button variant="outline" onClick={onClose}>Cancel</Button>
          <Button variant="primary" type="submit">Save</Button>
        </div>
      </form>
    </Dialog>
  );
}

export function ShortcutsDialog({ onClose }: Props) {
  const shortcuts = useStore((s) => s.catalog.shortcuts);
  const type = useStore((s) => s.viewer?.layers.find((l) => l.active)?.type);
  const groups = [...Map.groupBy(shortcuts, (s) => s.layer ?? 'Everywhere')];
  // what works right now comes first
  groups.sort(([a], [b]) => Number(b === type) - Number(a === type) || Number(b === 'Everywhere') - Number(a === 'Everywhere'));
  return (
    <Dialog open onOpenChange={onClose} title="Keyboard shortcuts" className="h-[38rem]" description="Those of a layer type work while such a layer is selected.">
      <div className="scroll -mx-4 min-h-0 flex-1 overflow-y-auto border-t px-4">
        {groups.map(([group, items]) => (
          <section key={group} className="py-2.5">
            <h3 className="pb-1 font-semibold">{group}</h3>
            {items.map(({ name, description, keys }) => (
              <div key={name} className="flex items-baseline justify-between gap-4 py-0.75">
                <span className="text-muted-foreground">{description}</span>
                <span className="flex shrink-0 gap-1.5">
                  {keys.map((k) => <kbd key={k.join()} className="bg-muted rounded-sm border px-1.5 font-sans"><Keys keys={k} className="text-xs opacity-100" /></kbd>)}
                </span>
              </div>
            ))}
          </section>
        ))}
      </div>
    </Dialog>
  );
}

/** Python asks before it overwrites something. */
export function Confirm() {
  const confirmation = useStore((s) => s.confirmation);
  const close = () => setStore({ confirmation: null });
  return (
    <AlertDialog.Root open={!!confirmation} onOpenChange={(open) => !open && close()}>
      <AlertDialog.Portal>
        <AlertDialog.Overlay className="fixed inset-0 z-40 bg-black/45" />
        <AlertDialog.Content className="bg-popover fixed top-1/2 left-1/2 z-50 grid w-[min(26rem,calc(100vw-2rem))] -translate-1/2 gap-3 rounded-lg border p-4 shadow-xl outline-none">
          <AlertDialog.Title className="text-[15px] font-semibold">Overwrite it?</AlertDialog.Title>
          <AlertDialog.Description className="text-muted-foreground break-words">{confirmation?.message}</AlertDialog.Description>
          <div className="flex justify-end gap-2">
            <AlertDialog.Cancel asChild><Button variant="outline">Cancel</Button></AlertDialog.Cancel>
            <AlertDialog.Action asChild>
              <Button variant="destructive" onClick={() => command(confirmation!.name, { ...confirmation!.arguments, overwrite: true })}>
                Overwrite
              </Button>
            </AlertDialog.Action>
          </div>
        </AlertDialog.Content>
      </AlertDialog.Portal>
    </AlertDialog.Root>
  );
}
