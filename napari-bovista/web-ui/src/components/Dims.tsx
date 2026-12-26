import { ChevronDown, Pause, Play } from 'lucide-react';
import { useState } from 'react';
import { command } from '@/connection';
import { formatNumber } from '@/lib/utils';
import { useStore, type DimSlider, type PlayMode } from '@/store';
import { Row } from './TopBar';
import { Button } from './ui/button';
import { NumberInput, Select, Slider, useDraft } from './ui/inputs';
import { Popover, PopoverContent, PopoverTrigger } from './ui/popover';

const MODES: [PlayMode, string][] = [['loop', 'Loop'], ['back_and_forth', 'Back and forth'], ['once', 'Once']];

/** A slider for each dimension that isn't shown. */
export function Dims() {
  const sliders = useStore((s) => s.viewer?.sliders);
  if (!sliders?.length) return null;
  return (
    <div className="bg-panel grid gap-0.5 border-t px-3 py-1.5">
      {sliders.map((slider) => <DimRow key={slider.axis} slider={slider} />)}
    </div>
  );
}

function DimRow({ slider }: { slider: DimSlider }) {
  const { axis, label, steps, point, unit } = slider;
  const playing = useStore((s) => (s.viewer?.playing?.axis === axis ? s.viewer.playing : null));
  const [fps, setFps] = useState(playing?.fps ?? 10);
  const [mode, setMode] = useState<PlayMode>(playing?.mode ?? 'loop');
  const [step, setStep] = useDraft(slider.step, (value) => command('step', { axis, value }));
  const change = (next: { fps?: number; mode?: PlayMode }) => {
    setFps(next.fps ?? fps);
    setMode(next.mode ?? mode);
    if (playing) command('play', { axis, fps, mode, ...next });
  };
  const isPlain = point === slider.step && (!unit || unit === 'px' || unit === 'pixel');
  return (
    <div className="flex h-7 items-center gap-2">
      <div className="flex">
        <Button
          size="tiny" className="rounded-r-none" aria-label={playing ? `Stop ${label}` : `Play ${label}`}
          onClick={() => (playing ? command('stop') : command('play', { axis, fps, mode }))}
        >
          {playing ? <Pause /> : <Play />}
        </Button>
        <Popover>
          <PopoverTrigger asChild>
            <Button size="tiny" aria-label={`Settings of ${label}`} className="w-4 rounded-l-none [&_svg]:size-3"><ChevronDown /></Button>
          </PopoverTrigger>
          <PopoverContent align="start" side="top" className="grid w-56 gap-2">
            <Row label="Steps per second">
              <NumberInput aria-label="Steps per second" className="w-14" min={0.1} max={100} step={0.1} value={fps} onChange={(value) => change({ fps: value })} />
            </Row>
            <Row label="Repeat">
              <Select label="Repeat" className="w-32" value={mode} options={MODES} onChange={(value) => change({ mode: value as PlayMode })} />
            </Row>
            <Row label="Slice thickness">
              <NumberInput
                aria-label="Slice thickness" className="w-14" min={0} step={0.1} value={slider.thickness}
                onChange={(value) => command('thickness', { axis, value })}
              />
            </Row>
            <p className="text-muted-foreground text-xs">Layers combine a thick slice as their “Thick slices” setting says.</p>
          </PopoverContent>
        </Popover>
      </div>
      <span title={label} className="text-muted-foreground max-w-32 shrink-0 truncate">{label}</span>
      <Slider label={label} min={0} max={steps - 1} value={[step]} onValueChange={([value]) => setStep(value)} />
      {!isPlain && (
        <span className="text-muted-foreground min-w-16 text-right whitespace-nowrap tabular-nums">
          {formatNumber(point, 0.01)} {unit}
        </span>
      )}
      <span className="flex items-center gap-1 whitespace-nowrap tabular-nums">
        <NumberInput aria-label={`${label}, step`} className="h-6 w-12" min={0} max={steps - 1} value={step} onChange={setStep} />
        <span className="text-muted-foreground min-w-9">/ {steps - 1}</span>
      </span>
    </div>
  );
}
