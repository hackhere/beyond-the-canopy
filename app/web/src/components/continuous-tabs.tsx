'use client';

import { useState, useEffect, type FC } from 'react';
import { motion, LayoutGroup } from 'motion/react';

interface TabItem {
  id: string;
  label: string;
}

interface ContinuousTabsProps {
  tabs?: TabItem[];
  defaultActiveId?: string;
  onChange?: (id: string) => void;
  /** Namespaces the sliding pill so several tab bars can share a page. */
  groupId?: string;
}

const DEFAULT_TABS: TabItem[] = [
  { id: 'home', label: 'Home' },
  { id: 'interactions', label: 'Interactions' },
  { id: 'resources', label: 'Resources' },
  { id: 'docs', label: 'Docs' },
];

export const ContinuousTabs: FC<ContinuousTabsProps> = ({
  tabs = DEFAULT_TABS,
  defaultActiveId = 'home',
  onChange,
  groupId = 'tabs',
}) => {
  const [active, setActive] = useState<string>(defaultActiveId);
  const [isMounted, setIsMounted] = useState<boolean>(false);

  useEffect(() => {
    requestAnimationFrame(() => setIsMounted(true));
  }, []);

  const handleChange = (id: string) => {
    setActive(id);
    onChange?.(id);
  };

  if (!isMounted) return null;

  return (
    <LayoutGroup id={groupId}>
      <nav className="theme-injected border-border bg-card shadow-[inset_0_-2px_4px_hsl(var(--foreground)/0.08), inset_0_1px_0_hsl(var(--background)/0.9), 0_4px_12px_hsl(var(--foreground)/0.03)] relative flex flex-wrap items-center gap-0.5 rounded-lg border p-1 transition-all duration-300">
        {tabs.map((tab) => {
          const isActive = active === tab.id;

          return (
            <button
              key={tab.id}
              onClick={() => handleChange(tab.id)}
              aria-pressed={isActive}
              className="relative rounded-md px-3 py-1.5 text-sm outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {isActive && (
                <motion.div
                  layoutId="active-pill"
                  transition={{
                    type: 'spring',
                    stiffness: 380,
                    damping: 30,
                    mass: 0.9,
                  }}
                  className="bg-primary absolute inset-0 rounded-md shadow-xs"
                />
              )}

              <motion.span
                layout="position"
                className={`relative z-10 text-sm font-medium transition-colors duration-200 ${
                  isActive
                    ? 'text-primary-foreground'
                    : 'text-muted-foreground hover:text-foreground'
                } `}
              >
                {tab.label}
              </motion.span>
            </button>
          );
        })}
      </nav>
    </LayoutGroup>
  );
};
