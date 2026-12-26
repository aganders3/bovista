import { cva, type VariantProps } from 'class-variance-authority';
import type { ComponentProps } from 'react';
import { cn } from '@/lib/utils';

const styles = cva(
  'inline-flex shrink-0 items-center justify-center gap-1.5 rounded-md whitespace-nowrap select-none transition-colors '
    + 'disabled:pointer-events-none disabled:opacity-40 [&_svg]:size-4 [&_svg]:shrink-0',
  {
    variants: {
      variant: {
        ghost: 'hover:bg-accent data-[state=open]:bg-accent aria-pressed:bg-selected',
        outline: 'border border-input bg-panel hover:bg-accent aria-pressed:bg-selected',
        primary: 'bg-primary text-primary-foreground hover:bg-primary/90 font-medium',
        destructive: 'bg-destructive text-white dark:text-black hover:bg-destructive/90 font-medium',
      },
      size: { default: 'h-8 px-3', small: 'h-7 px-2', icon: 'size-8', tiny: 'size-6 [&_svg]:size-3.5' },
    },
    defaultVariants: { variant: 'ghost', size: 'default' },
  },
);

export function Button({ className, variant, size, ...props }: ComponentProps<'button'> & VariantProps<typeof styles>) {
  return <button type="button" className={cn(styles({ variant, size }), className)} {...props} />;
}
