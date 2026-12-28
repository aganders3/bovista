import { useEffect, useRef, useState } from 'react';
import { Toaster } from 'sonner';
import { Console } from './components/Console';
import { Dims } from './components/Dims';
import { LayerList } from './components/LayerList';
import { Properties } from './components/Properties';
import { StatusBar } from './components/StatusBar';
import { ToolStrip } from './components/ToolStrip';
import { TopBar } from './components/TopBar';
import { Button } from './components/ui/button';
import { TooltipProvider } from './components/ui/tooltip';
import { changeRender, connect } from './connection';
import { useInput } from './input';
import { useStore } from './store';

export function App() {
  const canvas = useRef<HTMLCanvasElement>(null);
  // on a phone, the picture first
  const [isPanelOpen, setIsPanelOpen] = useState(() => innerWidth >= 768);
  const [isConsoleOpen, setIsConsoleOpen] = useState(false);
  // without much room, one at a time
  const isWide = () => matchMedia('(min-width: 768px), (min-width: 560px) and (orientation: landscape)').matches;
  const openPanel = (isOpen: boolean) => {
    setIsPanelOpen(isOpen);
    if (isOpen && !isWide()) setIsConsoleOpen(false);
  };
  const openConsole = (isOpen: boolean) => {
    setIsConsoleOpen(isOpen);
    if (isOpen && !isWide()) setIsPanelOpen(false);
  };
  const cursor = useStore((s) => s.viewer?.cursor);
  const height = useStore((s) => s.viewer?.size?.[0]);
  const width = useStore((s) => s.viewer?.size?.[1]);
  // napari's window decides the size if there is one, so fit that in the page
  const fit = width && height ? { width: `min(100cqw, ${(100 * width) / height}cqh)`, aspectRatio: `${width} / ${height}` } : {};
  const problem = useStore((s) => s.problem);
  const other = useStore((s) => s.renders.find((render) => render !== s.render));
  const isReady = useStore((s) => s.viewer !== null);
  useEffect(() => connect(canvas.current!), []);
  useInput(canvas);

  return (
    <TooltipProvider delayDuration={500}>
      <div className="page bg-panel grid h-dvh grid-rows-[auto_minmax(0,1fr)_auto]">
        <TopBar isPanelOpen={isPanelOpen} onPanel={openPanel} isConsoleOpen={isConsoleOpen} onConsole={openConsole} />
        <div className="flex min-h-0 flex-col-reverse wide:flex-row">
          {isPanelOpen && (
            <aside className="bg-panel flex h-[45%] shrink-0 flex-col overflow-y-auto border-t wide:h-auto wide:w-[300px] wide:border-t-0 wide:border-r">
              <LayerList />
              <Properties />
            </aside>
          )}
          <div className="flex min-h-0 min-w-0 flex-1 flex-col">
            <main className={`@container-size relative min-h-0 flex-1 ${width ? 'bg-neutral-700' : 'bg-black'}`}>
              <canvas
                ref={canvas} id="canvas" tabIndex={0} aria-label="Viewer" style={{ cursor, ...fit }}
                className={`absolute touch-none ${width ? 'inset-0 m-auto' : 'size-full'}`}
              />
              <ToolStrip />
              {!isReady && !problem && <Notice title="Starting…" />}
              {problem && (
                <Notice title={problem.title} text={problem.text} isSolid>
                  {problem.canReload && <Button variant="primary" onClick={() => location.reload()}>Reload</Button>}
                  {problem.isDrawing && other && (
                    <Button onClick={() => changeRender(other)}>
                      {other === 'server' ? 'Draw on the server instead' : 'Draw in this browser instead'}
                    </Button>
                  )}
                </Notice>
              )}
            </main>
            <Dims />
            {isConsoleOpen && <Console />}
          </div>
        </div>
        <StatusBar />
      </div>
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
      <div className="pointer-events-auto flex flex-wrap justify-center gap-2">{children}</div>
    </div>
  );
}
