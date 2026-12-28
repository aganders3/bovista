import { Pause, Play } from 'lucide-react';
import { command } from '@/connection';
import { formatNumber } from '@/lib/utils';
import { useStore, type DimSlider } from '@/store';
import { Button } from './ui/button';
import { NumberInput, Slider, useDraft } from './ui/inputs';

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
  const isViewOnly = useStore((s) => s.isViewOnly);
  const { axis, label, steps, point, unit } = slider;
  const isPlaying = useStore((s) => s.viewer?.playing === axis);
  const [step, setStep] = useDraft(slider.step, (value) => command('step', { axis, value }));
  const isPlain = point === slider.step && (!unit || unit === 'px' || unit === 'pixel');
  return (
    <div className="flex min-h-7 items-center gap-2">
      {!isViewOnly && (
        <Button
          size="tiny" aria-label={isPlaying ? `Stop ${label}` : `Play ${label}`}
          onClick={() => (isPlaying ? command('stop') : command('play', { axis }))}
        >
          {isPlaying ? <Pause /> : <Play />}
        </Button>
      )}
      <span title={label} className="text-muted-foreground max-w-16 shrink-0 truncate wide:max-w-32">{label}</span>
      <Slider label={label} disabled={isViewOnly} min={0} max={steps - 1} value={[step]} onValueChange={([value]) => setStep(value)} />
      {!isPlain && (
        <span className="text-muted-foreground hidden min-w-16 text-right whitespace-nowrap tabular-nums wide:block">
          {formatNumber(point, 0.01)} {unit}
        </span>
      )}
      <span className="flex items-center gap-1 whitespace-nowrap tabular-nums">
        {isViewOnly ? step : <NumberInput aria-label={`${label}, step`} min={0} max={steps - 1} value={step} onChange={setStep} />}
        <span className="text-muted-foreground min-w-9">/ {steps - 1}</span>
      </span>
    </div>
  );
}
