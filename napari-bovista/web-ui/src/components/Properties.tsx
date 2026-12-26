import { ChevronDown, Plus, Shuffle } from 'lucide-react';
import { useMemo, useState } from 'react';
import { command, send } from '@/connection';
import { cn } from '@/lib/utils';
import { useStore, type Colormap, type Control } from '@/store';
import { Button } from './ui/button';
import { Input, NumberInput, Select, Slider, Switch, useDraft } from './ui/inputs';
import { Popover, PopoverClose, PopoverContent, PopoverTrigger } from './ui/popover';
import { Tooltip } from './ui/tooltip';

type Of<K extends Control['kind']> = Extract<Control, { kind: K }>;
interface Props<K extends Control['kind']> { control: Of<K>; layer: string; onChange: (value: unknown) => void }

/** The active layer's settings, as web/controls.py lists them. */
export function Properties() {
  const active = useStore((s) => s.viewer?.active);
  const name = useStore((s) => s.viewer?.layers.find((l) => l.active)?.name);
  const selected = useStore((s) => s.viewer?.layers.filter((l) => l.selected).length ?? 0);
  const isReady = useStore((s) => s.viewer !== null);
  if (!isReady) return null;
  if (!active) {
    return (
      <p className="text-muted-foreground p-3">
        {selected > 1 ? `${selected} layers are selected. Select one to see its settings.` : 'Select a layer to see its settings.'}
      </p>
    );
  }
  const sections = Map.groupBy(active.controls, (control) => control.section);
  return (
    <section aria-label={`Settings of ${name}`} key={active.id} className="scroll min-h-0 flex-1 overflow-y-auto">
      {[...sections].map(([title, controls]) => (
        <Section key={title} title={title}>
          {controls.map((control) => <ControlRow key={control.name} control={control} layer={active.id} />)}
        </Section>
      ))}
      <Facts layer={active.id} />
    </section>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  const key = `closed:${title}`;
  const [isOpen, setIsOpen] = useState(() => !localStorage.getItem(key));
  const toggle = () => {
    if (isOpen) localStorage.setItem(key, '1');
    else localStorage.removeItem(key);
    setIsOpen(!isOpen);
  };
  return (
    <div className="border-b px-3 py-1.5 last:border-0">
      <button type="button" aria-expanded={isOpen} onClick={toggle} className="flex h-7 w-full items-center justify-between rounded-sm font-semibold">
        {title}
        <ChevronDown className={cn('text-muted-foreground size-3.5 transition-transform', !isOpen && '-rotate-90')} />
      </button>
      {isOpen && <div className="grid gap-1.5 pt-0.5 pb-2">{children}</div>}
    </div>
  );
}

function ControlRow({ control, layer }: { control: Control; layer: string }) {
  const onChange = (value: unknown) => send({ type: 'set', layer, name: control.name, value });
  if (control.kind === 'contrast') return <Contrast control={control} layer={layer} onChange={onChange} />;
  const View = VIEWS[control.kind] as (props: any) => React.ReactNode;
  const label = <span className={cn('text-muted-foreground leading-tight', control.hint && 'underline decoration-dotted underline-offset-3')}>{control.label}</span>;
  return (
    <div className={cn('grid min-h-7 items-center gap-2', control.kind === 'switch' ? 'grid-cols-[1fr_auto]' : 'grid-cols-[84px_minmax(0,1fr)]')}>
      {control.hint ? <Tooltip text={control.hint} side="right">{label}</Tooltip> : label}
      <View control={control} layer={layer} onChange={onChange} />
    </div>
  );
}

function RangeView({ control, onChange }: Props<'range'>) {
  const [value, setValue] = useDraft(control.value, onChange);
  const { min, max, step, label } = control;
  return (
    <div className="flex items-center gap-2">
      <Slider label={label} min={min} max={max} step={step} value={[value]} onValueChange={([v]) => setValue(v)} />
      <NumberInput aria-label={label} className="w-13" min={min} max={max} step={step} value={value} onChange={setValue} />
    </div>
  );
}

const NumberView = ({ control, onChange }: Props<'number'>) => (
  <NumberInput
    aria-label={control.label} className="w-full" min={control.min} max={control.max ?? undefined} step={control.step}
    value={control.value} onChange={onChange}
  />
);

const SelectView = ({ control, onChange }: Props<'select'>) => (
  <Select label={control.label} value={control.value} options={control.options} onChange={onChange} />
);

const SwitchView = ({ control, onChange }: Props<'switch'>) => (
  <Switch aria-label={control.label} checked={control.value} onCheckedChange={onChange} />
);

function ColorView({ control, onChange }: Props<'color'>) {
  const [value, setValue] = useDraft(control.value, onChange);
  return (
    <label className="border-input bg-background focus-within:border-ring flex h-7 items-center gap-2 rounded-md border px-1.5">
      <input type="color" aria-label={control.label} value={value} onChange={(e) => setValue(e.target.value)} className="sr-only" />
      <span className="size-4 rounded-sm border" style={{ background: value }} />
      <span className="tabular-nums">{value}</span>
    </label>
  );
}

function LabelView({ control, layer, onChange }: Props<'label'>) {
  return (
    <div className="flex items-center gap-1">
      <span
        title={control.color ? undefined : 'Background'} className="size-5 shrink-0 rounded-sm border"
        style={{ background: control.color ?? 'repeating-conic-gradient(var(--input) 0 25%, transparent 0 50%) 0 0 / 8px 8px' }}
      />
      <NumberInput aria-label="Label" className="w-full min-w-0" min={control.min} max={control.max} value={control.value} onChange={onChange} />
      <Tooltip text="Next unused label">
        <Button size="tiny" aria-label="Next unused label" onClick={() => command('new_label', { layer })}><Plus /></Button>
      </Tooltip>
      <Tooltip text="Shuffle colors">
        <Button size="tiny" aria-label="Shuffle colors" onClick={() => command('shuffle_colors', { layer })}><Shuffle /></Button>
      </Tooltip>
    </div>
  );
}

// ── Colormaps ───────────────────────────────────────────────────────────────

function gradient({ colors, categorical }: Colormap) {
  if (!categorical) return `linear-gradient(to right, ${colors.join(', ')})`;
  const stops = colors.map((c, i) => `${c} ${(100 * i) / colors.length}% ${(100 * (i + 1)) / colors.length}%`);
  return `linear-gradient(to right, ${stops.join(', ')})`;
}

function ColormapView({ control, onChange }: Props<'colormap'>) {
  const colormaps = useStore((s) => s.catalog.colormaps);
  const [filter, setFilter] = useState('');
  const shown = colormaps.filter(({ name, label }) => `${name} ${label}`.toLowerCase().includes(filter.toLowerCase()));
  return (
    <Popover onOpenChange={() => setFilter('')}>
      <PopoverTrigger
        aria-label={`Colormap: ${control.value.label}`}
        className="border-input bg-background flex h-7 w-full min-w-0 items-center gap-2 rounded-md border pr-1.5 pl-1.5"
      >
        <span className="h-3.5 w-12 shrink-0 rounded-sm" style={{ background: gradient(control.value) }} />
        <span className="min-w-0 flex-1 truncate text-left">{control.value.label}</span>
        <ChevronDown className="text-muted-foreground size-3.5 shrink-0" />
      </PopoverTrigger>
      <PopoverContent align="start" className="w-60 p-1.5">
        <Input
          autoFocus placeholder="Find a colormap" value={filter} onChange={(event) => setFilter(event.target.value)}
          onKeyDown={(event) => event.key === 'Enter' && shown.length && onChange(shown[0].name)}
        />
        <div className="scroll mt-1.5 max-h-72 overflow-y-auto">
          {shown.map((colormap) => (
            <PopoverClose asChild key={colormap.name}>
              <button
                type="button" aria-pressed={colormap.name === control.value.name} onClick={() => onChange(colormap.name)}
                className="hover:bg-accent aria-pressed:bg-selected flex h-7 w-full items-center gap-2 rounded-sm px-1.5 text-left"
              >
                <span className="h-3.5 w-20 shrink-0 rounded-sm" style={{ background: gradient(colormap) }} />
                <span className="truncate">{colormap.label}</span>
              </button>
            </PopoverClose>
          ))}
          {shown.length === 0 && <p className="text-muted-foreground p-1.5">No colormap has that name.</p>}
        </div>
      </PopoverContent>
    </Popover>
  );
}

// ── Contrast ────────────────────────────────────────────────────────────────

function Contrast({ control, layer, onChange }: Props<'contrast'>) {
  const { min, max, step, auto } = control;
  const [[low, high], setLimits] = useDraft(control.value, onChange);
  const histogram = useStore((s) => (s.details?.layer === layer ? s.details.histogram : null));
  const colormap = useStore((s) => s.viewer?.active?.controls.find((c) => c.kind === 'colormap')?.value as Colormap | undefined);
  const set = (next: number[]) => next[0] < next[1] && setLimits([next[0], next[1]]);
  const act = (to: string) => command('contrast', { layer, to });

  const outline = useMemo(() => {
    if (!histogram) return '';
    const span = max - min || 1;
    const width = (histogram.high - histogram.low) / histogram.heights.length;
    const x = (i: number) => (100 * (histogram.low + i * width - min)) / span;
    return `M${x(0)},40${histogram.heights.map((h, i) => `V${40 - 38 * h}H${x(i + 1)}`).join('')}V40Z`;
  }, [histogram, min, max]);
  const place = (value: number) => (100 * (value - min)) / (max - min || 1);
  const colors = colormap?.colors ?? ['#888888', '#ffffff'];

  return (
    <div className="grid gap-1.5 py-1">
      <div className="flex items-center justify-between">
        <span className="text-muted-foreground">{control.label}</span>
        <div className="flex gap-0.5 text-xs">
          <Tooltip text="Fit to the slice that's shown">
            <Button size="small" className="h-6 px-1.5" onClick={() => act('data')}>Fit</Button>
          </Tooltip>
          <Tooltip text="Use everything the data type can hold">
            <Button size="small" className="h-6 px-1.5" onClick={() => act('full')}>Full</Button>
          </Tooltip>
          {auto !== null && (
            <Tooltip text="Fit again for every slice">
              <Button size="small" className="h-6 px-1.5" aria-pressed={auto} onClick={() => act(auto ? 'fixed' : 'auto')}>Auto</Button>
            </Tooltip>
          )}
        </div>
      </div>
      <div className="px-[7px]">
        {outline && (
          <svg viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden className="block h-12 w-full border-b">
            <defs>
              <linearGradient id="contrast" gradientUnits="userSpaceOnUse" x1={place(low)} x2={place(high)} y1="0" y2="0">
                {colors.map((color, i) => <stop key={i} offset={i / (colors.length - 1)} stopColor={color} />)}
              </linearGradient>
              <clipPath id="within"><rect x={place(low)} width={Math.max(place(high) - place(low), 0)} height="40" /></clipPath>
            </defs>
            <path d={outline} className="fill-muted-foreground/35" />
            <path d={outline} fill="url(#contrast)" clipPath="url(#within)" stroke="var(--muted-foreground)" strokeWidth="1" vectorEffect="non-scaling-stroke" />
          </svg>
        )}
      </div>
      <Slider label="Contrast" min={min} max={max} step={step} value={[low, high]} onValueChange={set} />
      <div className="flex justify-between">
        <NumberInput aria-label="Lowest" className="w-20 text-left" step={step} value={low} onChange={(v) => set([v, high])} />
        <NumberInput aria-label="Highest" className="w-20" step={step} value={high} onChange={(v) => set([low, v])} />
      </div>
    </div>
  );
}

function Facts({ layer }: { layer: string }) {
  const facts = useStore((s) => (s.details?.layer === layer ? s.details.facts : null));
  if (!facts) return null;
  return (
    <Section title="Data">
      <dl className="grid grid-cols-[84px_minmax(0,1fr)] gap-x-2 gap-y-1">
        {facts.map(([name, value]) => (
          <div key={name} className="contents">
            <dt className="text-muted-foreground">{name}</dt>
            <dd title={value} className="truncate select-text">{value}</dd>
          </div>
        ))}
      </dl>
    </Section>
  );
}

const VIEWS = {
  range: RangeView, number: NumberView, select: SelectView, switch: SwitchView, color: ColorView, label: LabelView,
  colormap: ColormapView,
};
