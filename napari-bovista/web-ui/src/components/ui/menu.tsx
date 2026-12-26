// The same items for menus that open from a button and from a right click.
import { Check, ChevronRight } from 'lucide-react';
import { ContextMenu as Context, DropdownMenu as Dropdown } from 'radix-ui';
import type { ComponentProps, ReactNode } from 'react';
import { cn } from '@/lib/utils';

const CONTENT = 'bg-popover z-50 min-w-48 rounded-md border p-1 shadow-lg';
const ITEM = 'flex h-7 items-center gap-2 rounded-sm px-2 outline-none select-none data-[highlighted]:bg-accent '
  + 'data-[disabled]:pointer-events-none data-[disabled]:opacity-40 [&_svg]:size-3.5 [&_svg]:shrink-0';

export const Menu = Dropdown.Root;
export const MenuTrigger = Dropdown.Trigger;

export function MenuContent({ className, ...props }: ComponentProps<typeof Dropdown.Content>) {
  return (
    <Dropdown.Portal>
      <Dropdown.Content align="start" sideOffset={4} collisionPadding={8} className={cn(CONTENT, className)} {...props} />
    </Dropdown.Portal>
  );
}

type ItemProps = { icon?: ReactNode; keys?: ReactNode; destructive?: boolean };

export function MenuItem({ icon, keys, className, children, ...props }: ComponentProps<typeof Dropdown.Item> & ItemProps) {
  return (
    <Dropdown.Item className={cn(ITEM, className)} {...props}>
      <span className="text-muted-foreground grid w-4 place-items-center">{icon}</span>
      <span className="flex-1">{children}</span>
      {keys}
    </Dropdown.Item>
  );
}

export function MenuCheckbox({ keys, children, ...props }: ComponentProps<typeof Dropdown.CheckboxItem> & ItemProps) {
  return (
    <Dropdown.CheckboxItem className={ITEM} onSelect={(event) => event.preventDefault()} {...props}>
      <span className="grid w-4 place-items-center"><Dropdown.ItemIndicator><Check /></Dropdown.ItemIndicator></span>
      <span className="flex-1">{children}</span>
      {keys}
    </Dropdown.CheckboxItem>
  );
}

export function MenuLabel({ children }: { children: ReactNode }) {
  return <Dropdown.Label className="text-muted-foreground px-2 pt-1.5 pb-1 text-xs">{children}</Dropdown.Label>;
}

export const MenuSeparator = () => <Dropdown.Separator className="bg-border -mx-1 my-1 h-px" />;

export const ContextMenu = Context.Root;
export const ContextMenuTrigger = Context.Trigger;

export function ContextMenuContent({ className, ...props }: ComponentProps<typeof Context.Content>) {
  return (
    <Context.Portal>
      <Context.Content collisionPadding={8} className={cn(CONTENT, className)} {...props} />
    </Context.Portal>
  );
}

export function ContextMenuItem({ icon, keys, destructive, children, ...props }: ComponentProps<typeof Context.Item> & ItemProps) {
  return (
    <Context.Item className={cn(ITEM, destructive && 'text-destructive')} {...props}>
      <span className={cn('grid w-4 place-items-center', !destructive && 'text-muted-foreground')}>{icon}</span>
      <span className="flex-1">{children}</span>
      {keys}
    </Context.Item>
  );
}

export function ContextMenuSub({ label, icon, children }: { label: string; icon?: ReactNode; children: ReactNode }) {
  return (
    <Context.Sub>
      <Context.SubTrigger className={cn(ITEM, 'data-[state=open]:bg-accent')}>
        <span className="text-muted-foreground grid w-4 place-items-center">{icon}</span>
        <span className="flex-1">{label}</span>
        <ChevronRight />
      </Context.SubTrigger>
      <Context.Portal>
        <Context.SubContent collisionPadding={8} className={cn(CONTENT, 'min-w-36')}>{children}</Context.SubContent>
      </Context.Portal>
    </Context.Sub>
  );
}

export const ContextMenuSeparator = () => <Context.Separator className="bg-border -mx-1 my-1 h-px" />;
