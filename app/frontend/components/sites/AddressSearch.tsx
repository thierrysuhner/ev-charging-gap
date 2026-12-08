"use client";

/**
 * Address field with suggestions (ARIA combobox): typing searches Swiss addresses (swisstopo, lib/geocode.ts),
 * picking one hands its position to the form. Arrow keys move through the list, Enter picks (the first one if
 * none is marked, also once the answer arrives), Escape closes.
 */
import { Search } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import { searchAddresses, type AddressHit } from "@/lib/geocode";
import { useDebounced } from "@/lib/hooks";
import { S } from "@/lib/strings";

const MIN_CHARS = 3;

interface Found {
  q: string;
  hits: AddressHit[];
  failed: boolean;
}

export function AddressSearch({ inputClass, onPick }: { inputClass: string; onPick: (hit: AddressHit) => void }) {
  const base = useId();
  const listId = `${base}-list`;
  const statusId = `${base}-status`;
  const [text, setText] = useState("");
  const [picked, setPicked] = useState<string | null>(null);
  const [found, setFound] = useState<Found | null>(null);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  // Enter was pressed before the answer came: the text it was pressed on, whose first address to take
  const pickFirst = useRef<string | null>(null);

  const typed = text.trim();
  const query = useDebounced(typed, 250);
  const search = query.length >= MIN_CHARS && query !== picked;
  // while a new answer is on its way, the last list stays (no flicker); none below MIN_CHARS or once picked
  const shown = typed.length >= MIN_CHARS && typed !== picked ? found : null;
  const hits = shown?.hits ?? [];
  const busy = typed.length >= MIN_CHARS && typed !== picked && found?.q !== typed;
  const expanded = open && hits.length > 0;
  const act = active < hits.length ? active : -1;

  const pick = (h: AddressHit) => {
    pickFirst.current = null;
    setText(h.label);
    setPicked(h.label);
    setOpen(false);
    setActive(-1);
    onPick(h);
  };

  useEffect(() => {
    if (!search) return;
    const ctrl = new AbortController();
    searchAddresses(query, ctrl.signal).then(
      (h) => {
        setFound({ q: query, hits: h, failed: false });
        if (pickFirst.current === query && h.length) pick(h[0]);
      },
      () => {
        if (ctrl.signal.aborted) return;
        pickFirst.current = null;
        setFound({ q: query, hits: [], failed: true });
      },
    );
    return () => ctrl.abort();
    // pick only uses setters and onPick, which reads the form through a functional update
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query, search]);

  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if ((e.key === "ArrowDown" || e.key === "ArrowUp") && hits.length) {
      e.preventDefault();
      setOpen(true);
      const n = hits.length;
      setActive(e.key === "ArrowDown" ? (act + 1) % n : act <= 0 ? n - 1 : act - 1);
    } else if (e.key === "Escape" && expanded) {
      e.preventDefault();
      setOpen(false);
      setActive(-1);
    } else if (e.key === "Enter" && typed.length >= MIN_CHARS && typed !== picked) {
      // an address still to pick: Enter picks it and does not submit the form
      e.preventDefault();
      if (found?.q === typed && hits.length) pick(hits[act >= 0 ? act : 0]);
      else if (found?.q !== typed) pickFirst.current = typed;
    }
  };

  const status = busy
    ? S.sites.addressSearching
    : shown?.failed
      ? S.sites.addressFailed
      : shown && !hits.length
        ? S.sites.addressNone
        : S.sites.addressHelp;

  return (
    <div>
      <div className="relative">
        <Search
          size={15}
          aria-hidden
          className="pointer-events-none absolute left-3.5 top-[20px] -translate-y-1/2 text-fg-2"
        />
        <input
          id="add-address"
          type="text"
          role="combobox"
          aria-autocomplete="list"
          aria-expanded={expanded}
          aria-controls={listId}
          aria-activedescendant={expanded && act >= 0 ? `${base}-opt-${act}` : undefined}
          aria-describedby={statusId}
          autoComplete="off"
          spellCheck={false}
          enterKeyHint="search"
          className={`${inputClass} pl-10`}
          placeholder={S.sites.addressPlaceholder}
          value={text}
          onChange={(e) => {
            setText(e.target.value);
            setOpen(true);
            setActive(-1);
            pickFirst.current = null;
          }}
          onFocus={() => setOpen(true)}
          onBlur={() => setOpen(false)}
          onKeyDown={onKeyDown}
        />
        <ul
          id={listId}
          role="listbox"
          aria-label={S.sites.addressList}
          hidden={!expanded}
          className="absolute inset-x-0 top-full z-30 mt-1 overflow-hidden rounded-2xl border border-[var(--hairline)] bg-[var(--surface)] py-1 shadow-lg"
        >
          {hits.map((h, i) => (
            <li
              key={h.id}
              id={`${base}-opt-${i}`}
              role="option"
              aria-selected={i === act}
              // keep the focus in the field, so the click is not lost to its blur
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => pick(h)}
              onMouseEnter={() => setActive(i)}
              className={`cursor-pointer px-4 py-2 text-sm ${i === act ? "bg-[var(--surface-2)]" : ""}`}
            >
              {h.street}
              {h.town && <span className="text-fg-2"> {h.town}</span>}
            </li>
          ))}
        </ul>
      </div>
      <p id={statusId} aria-live="polite" className="mt-1 text-[12px] text-fg-2">
        {status}
        {expanded && <span className="sr-only"> {S.sites.addressCount(hits.length)}</span>}
      </p>
    </div>
  );
}
