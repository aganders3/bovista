// A Python console. web/console.py runs what's entered.
import { Play, Square, Trash2 } from 'lucide-react';
import { memo, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react';
import { send } from '@/connection';
import { useStore, type ConsoleCell } from '@/store';
import { cn } from '@/lib/utils';
import { IconButton } from './ui/icon-button';

const MAX_LINES = 8;

export function Console() {
  const cells = useStore((s) => s.console!.cells);
  const isRunning = cells.some((cell) => cell.isRunning);
  const log = useRef<HTMLDivElement>(null);
  const isAtEnd = useRef(true);
  useLayoutEffect(() => {
    if (isAtEnd.current) log.current!.scrollTop = log.current!.scrollHeight;
  }, [cells]);

  return (
    <section aria-label="Python console" className="bg-panel flex h-[45%] min-h-32 shrink-0 flex-col border-t font-mono text-xs">
      <div
        ref={log} role="log" tabIndex={0} aria-label="Output" className="scroll min-h-0 flex-1 overflow-auto px-3 py-2"
        onScroll={({ currentTarget: at }) => { isAtEnd.current = at.scrollHeight - at.scrollTop - at.clientHeight < 20; }}
      >
        {cells.length === 0 && (
          <p className="text-muted-foreground font-sans">
            <code className="text-foreground">viewer</code> is what you see here. Enter runs, Shift+Enter starts a new line and Tab completes.
          </p>
        )}
        {cells.map((cell) => <Cell key={cell.id} cell={cell} />)}
      </div>
      <Entry cells={cells} isRunning={isRunning} onRun={() => { isAtEnd.current = true; }} />
    </section>
  );
}

/** As a terminal would show it: without colors, and what's after \r replaces the line. */
function clean(text: string) {
  return text
    .replace(/\x1b\[[0-9;?]*[A-Za-z]/g, '')
    .replace(/\r+(?=\n|$)/g, '')
    .replace(/^.*\r/gm, '');
}

const Cell = memo(function Cell({ cell }: { cell: ConsoleCell }) {
  return (
    <div className="mb-2 select-text">
      <div className="flex gap-2">
        <span className="text-primary shrink-0">In [{cell.isRunning ? '*' : cell.number}]:</span>
        <pre className="min-w-0 font-[inherit] break-words whitespace-pre-wrap">{cell.code.trimEnd()}</pre>
      </div>
      {cell.outputs.map(({ kind, text }, i) => (kind === 'image'
        ? <img key={i} src={text} alt="Output" className="my-1 max-w-full rounded-sm bg-white" />
        : (
          <pre key={i} className={cn('font-[inherit] break-words whitespace-pre-wrap', kind === 'error' && 'text-destructive')}>
            {clean(text)}
          </pre>
        )))}
    </div>
  );
});

let lastRequest = 0;

function Entry({ cells, isRunning, onRun }: { cells: ConsoleCell[]; isRunning: boolean; onRun: () => void }) {
  const input = useRef<HTMLTextAreaElement>(null);
  const [lines, setLines] = useState(1);
  const [choice, setChoice] = useState<{ start: number; matches: string[]; at: number }>();
  const asked = useRef<{ request: number; text: string }>(undefined);
  const entered = useRef<string>(undefined); // sent, but not yet running
  const recalled = useRef<{ index: number; draft: string }>(undefined);
  const incomplete = useStore((s) => s.console!.incomplete);
  const completions = useStore((s) => s.console!.completions);

  const onEdit = () => {
    setLines(input.current!.value.split('\n').length);
    setChoice(undefined);
    asked.current = undefined;
  };
  const insert = (text: string, start = input.current!.selectionStart) => {
    input.current!.setRangeText(text, start, input.current!.selectionEnd, 'end');
    onEdit();
  };
  const replace = (text: string) => {
    input.current!.value = text;
    onEdit();
  };
  const run = (force = false) => {
    const code = input.current!.value;
    if (isRunning || !code.trim()) return;
    entered.current = code;
    onRun();
    send({ type: 'console_run', code, force });
  };

  useEffect(() => {
    if (matchMedia('(pointer: fine)').matches) input.current!.focus();
  }, []);
  const newest = cells.at(-1);
  useEffect(() => {
    if (entered.current === undefined || newest?.code !== entered.current) return;
    if (input.current!.value === entered.current) replace('');
    entered.current = recalled.current = undefined;
  }, [newest?.id]); // eslint-disable-line
  useEffect(() => {
    if (entered.current !== undefined && input.current!.value === entered.current) insert(`\n${' '.repeat(incomplete!.indent)}`);
    entered.current = undefined;
  }, [incomplete]); // eslint-disable-line
  useEffect(() => {
    if (!completions || completions.request !== asked.current?.request) return;
    const { start, matches } = completions;
    if (matches.length === 1) insert(matches[0], start);
    else if (matches.length) setChoice({ start, matches, at: 0 });
  }, [completions]); // eslint-disable-line

  const recall = (direction: 1 | -1) => {
    const index = (recalled.current?.index ?? cells.length) + direction;
    if (index < 0 || index > cells.length || (direction === 1 && !recalled.current)) return;
    const draft = recalled.current?.draft ?? input.current!.value;
    recalled.current = index === cells.length ? undefined : { index, draft };
    replace(index === cells.length ? draft : cells[index].code);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.nativeEvent.isComposing) return;
    const { value, selectionStart: start, selectionEnd: end } = event.currentTarget;
    const { key, shiftKey } = event;
    const done = (action: () => void) => {
      event.preventDefault();
      action();
    };
    if (choice) {
      const { matches, at } = choice;
      const move = (by: number) => done(() => setChoice({ ...choice, at: (at + by + matches.length) % matches.length }));
      if (key === 'ArrowDown' || (key === 'Tab' && !shiftKey)) return move(1);
      if (key === 'ArrowUp' || key === 'Tab') return move(-1);
      if (key === 'Enter') return done(() => insert(matches[at], choice.start));
      if (key === 'Escape') return done(() => setChoice(undefined));
      if (key === 'ArrowLeft' || key === 'ArrowRight') setChoice(undefined);
    }
    if (key === 'Enter' && !shiftKey) return done(() => run(event.metaKey || event.ctrlKey));
    if (key === 'c' && event.ctrlKey && isRunning && start === end) return done(interrupt);
    if (key === 'Escape') return done(() => document.getElementById('canvas')!.focus());
    if (key === 'Tab' && !shiftKey) {
      return done(() => {
        const before = value.slice(0, start);
        if (!before.slice(before.lastIndexOf('\n') + 1).trim()) return insert('    ');
        if (isRunning) return;
        asked.current = { request: ++lastRequest, text: value };
        send({ type: 'console_complete', code: before, request: lastRequest });
      });
    }
    if (start !== end || shiftKey) return;
    if (key === 'ArrowUp' && !value.slice(0, start).includes('\n')) done(() => recall(-1));
    if (key === 'ArrowDown' && !value.slice(end).includes('\n')) done(() => recall(1));
  };

  return (
    <div className="relative flex items-start gap-1 border-t py-1 pr-1 pl-3">
      {choice && (
        <ul role="listbox" id="completions" aria-label="Completions" className="scroll bg-popover absolute bottom-full left-3 z-10 mb-1 max-h-40 max-w-[calc(100%-24px)] min-w-40 overflow-y-auto rounded-md border p-1 shadow-lg">
          {choice.matches.map((match, i) => (
            <li
              key={match} id={`completion-${i}`} role="option" aria-selected={i === choice.at}
              ref={i === choice.at ? (item) => item?.scrollIntoView({ block: 'nearest' }) : undefined}
              onPointerDown={keepFocus} onMouseDown={keepFocus}
              onClick={() => insert(match, choice.start)}
              className="hover:bg-accent aria-selected:bg-selected truncate rounded-sm px-2 py-0.5 pointer-coarse:py-2"
            >
              {match}
            </li>
          ))}
        </ul>
      )}
      <textarea
        ref={input} rows={Math.min(lines, MAX_LINES)} aria-label="Python code" placeholder="Python"
        aria-controls={choice && 'completions'} aria-activedescendant={choice && `completion-${choice.at}`}
        spellCheck={false} autoComplete="off" autoCorrect="off" autoCapitalize="off"
        onInput={onEdit} onKeyDown={onKeyDown}
        className="scroll placeholder:text-muted-foreground min-w-0 flex-1 resize-none bg-transparent py-1.5 font-[inherit] leading-4 outline-none pointer-coarse:py-2 pointer-coarse:leading-5"
      />
      {/* pressing a button leaves the keyboard in the text */}
      <div className="flex gap-1" onPointerDown={keepFocus} onMouseDown={keepFocus}>
        {isRunning
          ? <IconButton text="Stop" side="top" onClick={interrupt}><Square className="fill-current" /></IconButton>
          : <IconButton text="Run" side="top" onClick={() => run(true)}><Play /></IconButton>}
        <IconButton text="Clear" side="top" disabled={isRunning || !cells.length} onClick={() => send({ type: 'console_clear' })}><Trash2 /></IconButton>
      </div>
    </div>
  );
}

const keepFocus = (event: { preventDefault: () => void }) => event.preventDefault();
const interrupt = () => send({ type: 'console_interrupt' });
