import { X } from 'lucide-react';
import { Dialog as Primitive } from 'radix-ui';
import type { ReactNode } from 'react';
import { cn } from '@/lib/utils';
import { Button } from './button';

export function Dialog({ open, onOpenChange, title, description, className, children }: {
  open: boolean; onOpenChange: (open: boolean) => void; title: string; description?: ReactNode; className?: string;
  children: ReactNode;
}) {
  return (
    <Primitive.Root open={open} onOpenChange={onOpenChange}>
      <Primitive.Portal>
        <Primitive.Overlay className="fixed inset-0 z-40 bg-black/45" />
        <Primitive.Content
          {...(description ? {} : { 'aria-describedby': undefined })}
          className={cn(
            'bg-popover fixed top-1/2 left-1/2 z-50 flex max-h-[85dvh] w-[min(34rem,calc(100vw-2rem))] -translate-1/2',
            'flex-col gap-3 rounded-lg border p-4 shadow-xl outline-none', className,
          )}
        >
          <div className="flex items-start justify-between gap-4">
            <div>
              <Primitive.Title className="text-[15px] font-semibold">{title}</Primitive.Title>
              {description && (
                <Primitive.Description className="text-muted-foreground mt-0.5">{description}</Primitive.Description>
              )}
            </div>
            <Primitive.Close asChild>
              <Button size="tiny" aria-label="Close" className="-mt-0.5 -mr-1"><X /></Button>
            </Primitive.Close>
          </div>
          {children}
        </Primitive.Content>
      </Primitive.Portal>
    </Primitive.Root>
  );
}
