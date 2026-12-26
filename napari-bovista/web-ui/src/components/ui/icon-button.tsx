import type { ComponentProps } from 'react';
import { Button } from './button';
import { Tooltip } from './tooltip';

/** A button that only shows an icon, with a tooltip that says what it does. */
export function IconButton({ text, keys, side, ...props }:
  ComponentProps<typeof Button> & { text: string } & Pick<ComponentProps<typeof Tooltip>, 'keys' | 'side'>) {
  return (
    <Tooltip text={text} keys={keys} side={side}>
      <Button size="icon" aria-label={text} {...props} />
    </Tooltip>
  );
}
