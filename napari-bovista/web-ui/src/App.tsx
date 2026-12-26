import { FolderOpen } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { Toaster } from 'sonner';
import { Dims } from './components/Dims';
import { LayerList } from './components/LayerList';
import { Properties } from './components/Properties';
import { StatusBar } from './components/StatusBar';
import { ToolStrip } from './components/ToolStrip';
import { TopBar, type DialogName } from './components/TopBar';
import { Confirm, OpenDialog, SaveDialog, ShortcutsDialog } from './components/dialogs';
import { Button } from './components/ui/button';
import { TooltipProvider } from './components/ui/tooltip';
import { connect, openFiles } from './connection';
import { useInput } from './input';
import { useStore } from './store';

export function App() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [dialog, setDialog] = useState<DialogName | null>(null);
  const cursor = useStore((s) => s.viewer?.cursor);
  const isEmpty = useStore((s) => s.viewer?.layers.length === 0);
  const problem = useStore((s) => s.problem);
  const isReady = useStore((s) => s.viewer !== null);
  const isDragging = useFileDrop();
  useEffect(() => connect(canvas.current!), []);
  useInput(canvas);
  const close = () => setDialog(null);

  return (
    <TooltipProvider delayDuration={500}>
      <div className="page bg-panel grid h-dvh grid-rows-[auto_minmax(0,1fr)_auto]">
        <TopBar onDialog={setDialog} />
        <div className="grid min-h-0 grid-cols-[300px_minmax(0,1fr)]">
          <aside className="bg-panel flex min-h-0 flex-col border-r">
            <LayerList />
            <Properties />
          </aside>
          <div className="flex min-w-0 flex-col">
            <main className="relative min-h-0 flex-1 bg-black">
              <canvas
                ref={canvas} id="canvas" tabIndex={0} aria-label="Viewer" style={{ cursor }}
                className="absolute size-full touch-none"
              />
              <ToolStrip />
              {isEmpty && !problem && (
                <Notice title="Nothing is open yet" text="Drop files here, or pick some.">
                  <Button variant="primary" onClick={() => setDialog('open')}><FolderOpen />Open…</Button>
                </Notice>
              )}
              {!isReady && !problem && <Notice title="Starting…" />}
              {problem && (
                <Notice title={problem.title} text={problem.text} isSolid>
                  {problem.canReload && <Button variant="primary" onClick={() => location.reload()}>Reload</Button>}
                </Notice>
              )}
              {isDragging && (
                <div className="border-primary bg-primary/15 pointer-events-none absolute inset-2 grid place-items-center rounded-lg border-2 border-dashed text-base font-medium text-white">
                  Drop to open
                </div>
              )}
            </main>
            <Dims />
          </div>
        </div>
        <StatusBar />
      </div>
      {dialog === 'open' && <OpenDialog onClose={close} />}
      {dialog === 'save' && <SaveDialog onClose={close} />}
      {dialog === 'shortcuts' && <ShortcutsDialog onClose={close} />}
      <Confirm />
      <Toaster
        position="top-right" offset={{ top: 'calc(56px + var(--inset-top))', right: 'calc(12px + var(--inset-right))' }} closeButton
        toastOptions={{ style: { background: 'var(--popover)', color: 'var(--foreground)', borderColor: 'var(--border)' } }}
      />
    </TooltipProvider>
  );
}

function Notice({ title, text, isSolid, children }: { title: string; text?: string; isSolid?: boolean; children?: React.ReactNode }) {
  return (
    <div className={`absolute inset-0 grid place-content-center justify-items-center gap-3 p-6 text-center text-white ${isSolid ? 'bg-black/75' : 'pointer-events-none'}`}>
      <div role="status">
        <p className="text-base font-medium">{title}</p>
        {text && <p className="mt-1 max-w-96 text-white/65">{text}</p>}
      </div>
      <div className="pointer-events-auto">{children}</div>
    </div>
  );
}

/** Opens files that are dropped anywhere. */
function useFileDrop() {
  const [isDragging, setIsDragging] = useState(false);
  useEffect(() => {
    const stop = new AbortController();
    const listen = (type: string, listener: (event: DragEvent) => void) =>
      window.addEventListener(type, (event) => {
        if ((event as DragEvent).dataTransfer?.types.includes('Files')) listener(event as DragEvent);
      }, { signal: stop.signal });
    listen('dragover', (event) => {
      event.preventDefault();
      setIsDragging(true);
    });
    listen('dragleave', (event) => { if (!event.relatedTarget) setIsDragging(false); });
    listen('drop', (event) => {
      event.preventDefault();
      setIsDragging(false);
      openFiles([...event.dataTransfer!.files]);
    });
    return () => stop.abort();
  }, []);
  return isDragging;
}
