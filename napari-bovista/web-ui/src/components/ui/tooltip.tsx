import { Tooltip as Primitive } from 'radix-ui';
import type { ReactNode } from 'react';

export const TooltipProvider = Primitive.Provider;

export function Tooltip({ text, side = 'bottom', children }: {
  text: ReactNode; side?: 'top' | 'right' | 'bottom' | 'left'; children: ReactNode;
}) {
  return (
    <Primitive.Root>
      <Primitive.Trigger asChild>{children}</Primitive.Trigger>
      <Primitive.Portal>
        <Primitive.Content
          side={side} sideOffset={6} collisionPadding={8}
          className="bg-foreground text-background z-50 max-w-64 rounded-sm px-2 py-1 text-xs"
        >
          {text}
        </Primitive.Content>
      </Primitive.Portal>
    </Primitive.Root>
  );
}
