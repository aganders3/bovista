import { Popover as Primitive } from 'radix-ui';
import type { ComponentProps } from 'react';
import { cn } from '@/lib/utils';

export const Popover = Primitive.Root;
export const PopoverTrigger = Primitive.Trigger;
export const PopoverClose = Primitive.Close;

export function PopoverContent({ className, ...props }: ComponentProps<typeof Primitive.Content>) {
  return (
    <Primitive.Portal>
      <Primitive.Content
        sideOffset={4} collisionPadding={8}
        className={cn('bg-popover z-50 w-64 rounded-md border p-3 shadow-lg outline-none', className)} {...props}
      />
    </Primitive.Portal>
  );
}
