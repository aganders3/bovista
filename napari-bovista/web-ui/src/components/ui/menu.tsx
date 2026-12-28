import { Check } from 'lucide-react';
import { DropdownMenu as Dropdown } from 'radix-ui';
import type { ComponentProps, ReactNode } from 'react';
import { cn } from '@/lib/utils';

const CONTENT = 'bg-popover z-50 min-w-48 rounded-md border p-1 shadow-lg';
const ITEM = 'flex h-7 pointer-coarse:h-10 items-center gap-2 rounded-sm px-2 outline-none select-none data-[highlighted]:bg-accent '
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

export function MenuItem({ icon, className, children, ...props }: ComponentProps<typeof Dropdown.Item> & {
  icon?: ReactNode;
}) {
  return (
    <Dropdown.Item className={cn(ITEM, className)} {...props}>
      <span className="text-muted-foreground grid w-4 place-items-center">{icon}</span>
      <span className="flex-1">{children}</span>
    </Dropdown.Item>
  );
}

export function MenuCheckbox({ children, ...props }: ComponentProps<typeof Dropdown.CheckboxItem>) {
  return (
    <Dropdown.CheckboxItem className={ITEM} onSelect={(event) => event.preventDefault()} {...props}>
      <span className="grid w-4 place-items-center"><Dropdown.ItemIndicator><Check /></Dropdown.ItemIndicator></span>
      <span className="flex-1">{children}</span>
    </Dropdown.CheckboxItem>
  );
}

export function MenuLabel({ children }: { children: ReactNode }) {
  return <Dropdown.Label className="text-muted-foreground px-2 pt-1.5 pb-1 text-xs">{children}</Dropdown.Label>;
}

export const MenuSeparator = () => <Dropdown.Separator className="bg-border -mx-1 my-1 h-px" />;
