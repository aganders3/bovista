import { Check, ChevronDown } from 'lucide-react';
import { Select as SelectPrimitive, Slider as SliderPrimitive, Switch as SwitchPrimitive } from 'radix-ui';
import { useEffect, useRef, useState, type ComponentProps } from 'react';
import { cn, formatNumber } from '@/lib/utils';

/** What everything that holds a value looks like. */
export const FIELD = 'border-input bg-background h-7 pointer-coarse:h-9 rounded-md border px-2 outline-none focus-visible:border-ring disabled:opacity-40';

export function Input({ className, ...props }: ComponentProps<'input'>) {
  return <input spellCheck={false} autoComplete="off" className={cn(FIELD, 'w-full', className)} {...props} />;
}

/** Takes effect on Enter or when it loses focus. Escape takes back what was typed. */
export function NumberInput({ value, onChange, min = -Infinity, max = Infinity, step = 1, className, ...props }: Omit<ComponentProps<'input'>, 'onChange'> & {
  value: number; onChange: (value: number) => void; min?: number; max?: number; step?: number;
}) {
  const [text, setText] = useState<string>();
  const isCancelled = useRef(false);
  const shown = formatNumber(value, step);
  const typed = text?.trim() && Number.isFinite(Number(text)) ? Number(text) : undefined;
  const finish = () => {
    if (typed !== undefined && text !== shown && !isCancelled.current) onChange(Math.min(Math.max(typed, min), max));
    isCancelled.current = false;
    setText(undefined);
  };
  return (
    <input
      inputMode="decimal" autoComplete="off" value={text ?? shown}
      onFocus={(event) => event.target.select()}
      onChange={(event) => setText(event.target.value)}
      onBlur={finish}
      onKeyDown={(event) => {
        if (event.key === 'Enter') event.currentTarget.blur();
        if (event.key === 'Escape') {
          event.stopPropagation();
          isCancelled.current = true; // that's before the text is gone
          event.currentTarget.blur();
        }
        const direction = { ArrowUp: 1, ArrowDown: -1 }[event.key];
        if (direction) {
          event.preventDefault();
          setText(undefined);
          const current = typed ?? value;
          onChange(Math.min(Math.max(current + direction * step * (event.shiftKey ? 10 : 1), min), max));
        }
      }}
      className={cn(FIELD, 'w-13 pointer-coarse:w-16 px-1.5 text-right tabular-nums', className)} {...props}
    />
  );
}

export function Slider({ className, label, ...props }: ComponentProps<typeof SliderPrimitive.Root> & {
  label: string;
}) {
  const thumbs = props.value?.length ?? 1;
  return (
    <SliderPrimitive.Root
      className={cn('relative flex h-5 pointer-coarse:h-9 w-full touch-none items-center select-none', className)} {...props}
    >
      <SliderPrimitive.Track className="bg-input relative h-1 flex-1 rounded-full">
        <SliderPrimitive.Range className="bg-primary absolute h-full rounded-full" />
      </SliderPrimitive.Track>
      {Array.from({ length: thumbs }, (_, i) => (
        <SliderPrimitive.Thumb
          key={i} aria-label={thumbs === 2 ? `${label}, ${['lowest', 'highest'][i]}` : label}
          className={cn(
            'border-primary block size-3.5 pointer-coarse:size-6 rounded-full border-2 bg-white shadow-sm dark:bg-[oklch(0.95_0_0)]',
            'focus-visible:outline-offset-1',
          )}
        />
      ))}
    </SliderPrimitive.Root>
  );
}

export function Switch(props: ComponentProps<typeof SwitchPrimitive.Root>) {
  return (
    <SwitchPrimitive.Root
      className="bg-input data-[state=checked]:bg-primary h-4.5 w-8 shrink-0 rounded-full p-0.5 transition-colors pointer-coarse:h-6.5 pointer-coarse:w-11 focus-visible:outline-offset-1"
      {...props}
    >
      <SwitchPrimitive.Thumb className="block size-3.5 rounded-full bg-white shadow-sm transition-transform data-[state=checked]:translate-x-3.5 pointer-coarse:size-5.5 pointer-coarse:data-[state=checked]:translate-x-4.5" />
    </SwitchPrimitive.Root>
  );
}

export function Select({ value, onChange, options, label }: {
  value: string; onChange: (value: string) => void; options: [string, string][]; label: string;
}) {
  return (
    <SelectPrimitive.Root value={value} onValueChange={onChange}>
      <SelectPrimitive.Trigger
        aria-label={label}
        className={cn(FIELD, 'flex w-full min-w-0 items-center justify-between gap-1 text-left')}
      >
        <span className="truncate"><SelectPrimitive.Value /></span>
        <ChevronDown className="text-muted-foreground size-3.5 shrink-0" />
      </SelectPrimitive.Trigger>
      <SelectPrimitive.Portal>
        <SelectPrimitive.Content
          position="popper" sideOffset={4} collisionPadding={8}
          className="bg-popover z-50 max-h-(--radix-select-content-available-height) min-w-(--radix-select-trigger-width) rounded-md border shadow-lg"
        >
          <SelectPrimitive.Viewport className="p-1">
            {options.map(([option, text]) => (
              <SelectPrimitive.Item
                key={option} value={option}
                className="data-[highlighted]:bg-accent flex h-7 pointer-coarse:h-10 items-center gap-2 rounded-sm pr-3 pl-7 outline-none select-none"
              >
                <SelectPrimitive.ItemIndicator className="absolute left-3"><Check className="size-3.5" /></SelectPrimitive.ItemIndicator>
                <SelectPrimitive.ItemText>{text}</SelectPrimitive.ItemText>
              </SelectPrimitive.Item>
            ))}
          </SelectPrimitive.Viewport>
        </SelectPrimitive.Content>
      </SelectPrimitive.Portal>
    </SelectPrimitive.Root>
  );
}

/** What a control shows while it's dragged is what the user chose, not Python's late echo of it. */
export function useDraft<T>(value: T, send: (value: T) => void): [T, (value: T) => void] {
  const [draft, setDraft] = useState<{ value: T }>();
  useEffect(() => {
    if (!draft) return;
    const frame = requestAnimationFrame(() => send(draft.value)); // at most once per frame
    const timer = setTimeout(() => setDraft(undefined), 500);
    return () => {
      cancelAnimationFrame(frame);
      clearTimeout(timer);
    };
    // `send` is new on every render, and `draft` is what matters
  }, [draft]);
  return [draft ? draft.value : value, (next) => setDraft({ value: next })];
}
