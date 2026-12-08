"use client";

/**
 * Content layer: the map, edge to edge. MapLibre (swisstopo basemap) under deck.gl polygons.
 * Loaded only in the browser (next/dynamic with ssr: false in MapApp).
 */
import { FlyToInterpolator, WebMercatorViewport, type MapViewState, type PickingInfo } from "@deck.gl/core";
import { PolygonLayer, SolidPolygonLayer } from "@deck.gl/layers";
import DeckGL from "@deck.gl/react";
import { setWorkerUrl } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import { useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import { Map as MapLibre } from "react-map-gl/maplibre";
import { loadStyle, type LoadedStyle } from "@/lib/mapStyle";

// MapLibre 6 loads its module worker via import.meta.url, which bundlers cannot always resolve.
// The worker is copied to public/vendor by "postinstall" and served as a plain static file.
if (typeof window !== "undefined") setWorkerUrl(`${window.location.origin}/vendor/maplibre-gl-worker.mjs`);

export const CH_BOUNDS: [[number, number], [number, number]] = [
  [5.956, 45.818],
  [10.492, 47.808],
];
/**
 * Area with basemap content. The tiles of ch.swisstopo.base.vt are announced for 3.57–13.66° E,
 * 44.18–48.88° N, but the content stops slightly inside (in the east about 0.15°), so the limit sits a bit
 * further in; outside it only the background colour shows.
 */
export const BASEMAP_BOUNDS: [[number, number], [number, number]] = [
  [3.8, 44.3],
  [13.45, 48.75],
];
const MAX_ZOOM = 16;

// Web Mercator world units at zoom 0 (512 px wide, y grows to the north), as deck.gl uses them
const lngToX = (lng: number) => ((lng + 180) / 360) * 512;
const xToLng = (x: number) => (x / 512) * 360 - 180;
const latToY = (lat: number) => 256 + (256 / Math.PI) * Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
const yToLat = (y: number) => (360 / Math.PI) * Math.atan(Math.exp(((y - 256) * Math.PI) / 256)) - 90;

/**
 * Keeps the visible map inside the basemap: no zooming out beyond the point where the map edge would
 * show, and no panning past it. `insetLeft` (px) is covered by the sidebar and may reach past the western
 * edge; otherwise the edge would push Switzerland under the sidebar on smaller windows.
 */
export function constrainView(v: MapViewState, width: number, height: number, insetLeft = 0): MapViewState {
  const [[w, s], [e, n]] = BASEMAP_BOUNDS;
  const x0 = lngToX(w);
  const x1 = lngToX(e);
  const y0 = latToY(s);
  const y1 = latToY(n);
  const visibleW = Math.max(width - insetLeft, 1);
  const minZoom = Math.max(Math.log2(visibleW / (x1 - x0)), Math.log2(height / (y1 - y0)));
  const zoom = Math.min(MAX_ZOOM, Math.max(minZoom, v.zoom));
  const halfW = width / 2 / 2 ** zoom;
  const halfH = height / 2 / 2 ** zoom;
  const inset = insetLeft / 2 ** zoom;
  const clamp = (val: number, lo: number, hi: number) => (lo > hi ? (lo + hi) / 2 : Math.min(hi, Math.max(lo, val)));
  const x = clamp(lngToX(v.longitude), x0 + halfW - inset, x1 - halfW);
  const y = clamp(latToY(v.latitude), y0 + halfH, y1 - halfH);
  return { ...v, zoom, minZoom, maxZoom: MAX_ZOOM, longitude: xToLng(x), latitude: yToLat(y) };
}

type Quad = [number, number][];

export interface MapCanvasHandle {
  zoomBy: (delta: number) => void;
  fitSwitzerland: () => void;
  flyToCell: (index: number) => void;
}

export interface MapCanvasProps {
  polygons: number[][];
  colors: Uint8Array | null;
  gapIndices: number[];
  showGap: boolean;
  /** cells outlined as planned sites (coverage plan) */
  marked?: number[];
  selected: number | null;
  dark: boolean;
  reducedMotion: boolean;
  padding: { left: number; right: number; top: number; bottom: number };
  /** width (px) at the left edge covered by the open sidebar */
  insetLeft: number;
  onHover: (info: { index: number; x: number; y: number } | null) => void;
  onSelect: (index: number | null) => void;
  /** next/dynamic does not forward refs, so the handle travels as a prop */
  apiRef: React.Ref<MapCanvasHandle>;
}

function fit(width: number, height: number, padding: MapCanvasProps["padding"], insetLeft: number): MapViewState {
  const w = Math.max(width, padding.left + padding.right + 100);
  const h = Math.max(height, padding.top + padding.bottom + 100);
  const vp = new WebMercatorViewport({ width: w, height: h }).fitBounds(CH_BOUNDS, { padding });
  return constrainView(
    { longitude: vp.longitude, latitude: vp.latitude, zoom: vp.zoom, pitch: 0, bearing: 0 },
    width,
    height,
    insetLeft,
  );
}

export default function MapCanvas(props: MapCanvasProps) {
  const { polygons, colors, gapIndices, showGap, marked, selected, dark, reducedMotion, padding, insetLeft, onHover, onSelect, apiRef } =
    props;
  const [viewState, setViewState] = useState<MapViewState>(() =>
    typeof window === "undefined"
      ? { longitude: 8.23, latitude: 46.8, zoom: 7 }
      : fit(window.innerWidth, window.innerHeight, padding, insetLeft),
  );
  // true until the user pans or zooms: then opening or closing the sidebar re-centres Switzerland
  const fitted = useRef(true);
  const inset = useRef(insetLeft);
  const [style, setStyle] = useState<LoadedStyle | null>(null);

  useEffect(() => {
    let alive = true;
    loadStyle(dark).then((s) => alive && setStyle(s));
    return () => {
      alive = false;
    };
  }, [dark]);

  const quads: Quad[] = useMemo(
    () => polygons.map((p) => [[p[0], p[1]], [p[2], p[3]], [p[4], p[5]], [p[6], p[7]]]),
    [polygons],
  );
  const indices = useMemo(() => quads.map((_, i) => i), [quads]);

  const transition = (duration: number) =>
    reducedMotion ? {} : { transitionDuration: duration, transitionInterpolator: new FlyToInterpolator() };
  const constrain = (v: MapViewState) => constrainView(v, window.innerWidth, window.innerHeight, inset.current);

  // a smaller window may need a higher minimum zoom
  useEffect(() => {
    const onResize = () => setViewState((v) => constrainView(v, window.innerWidth, window.innerHeight, inset.current));
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  // sidebar opened or closed: keep Switzerland centred in the free area (or only re-apply the limits)
  const paddingKey = `${padding.left},${padding.right},${padding.top},${padding.bottom},${insetLeft}`;
  const lastPadding = useRef(paddingKey);
  useEffect(() => {
    inset.current = insetLeft;
    if (lastPadding.current === paddingKey) return;
    lastPadding.current = paddingKey;
    const w = window.innerWidth;
    const h = window.innerHeight;
    setViewState((v) =>
      fitted.current
        ? { ...fit(w, h, padding, insetLeft), ...(reducedMotion ? {} : { transitionDuration: 400, transitionInterpolator: new FlyToInterpolator() }) }
        : constrainView(v, w, h, insetLeft),
    );
  }, [paddingKey, padding, insetLeft, reducedMotion]);

  useImperativeHandle(apiRef, () => ({
    zoomBy: (delta) => {
      fitted.current = false;
      setViewState((v) => ({ ...constrain({ ...v, zoom: v.zoom + delta }), ...transition(250) }));
    },
    fitSwitzerland: () => {
      fitted.current = true;
      setViewState({ ...fit(window.innerWidth, window.innerHeight, padding, insetLeft), ...transition(600) });
    },
    flyToCell: (i) => {
      const q = quads[i];
      if (!q) return;
      const lon = (q[0][0] + q[2][0]) / 2;
      const lat = (q[0][1] + q[2][1]) / 2;
      fitted.current = false;
      setViewState((v) => ({ ...constrain({ ...v, longitude: lon, latitude: lat, zoom: Math.max(v.zoom, 11) }), ...transition(800) }));
    },
  }));

  const getQuad = (i: number) => quads[i];

  const layers = [
    new SolidPolygonLayer<number>({
      id: "cells",
      data: indices,
      getPolygon: getQuad,
      getFillColor: (_: number, { index }: { index: number }) =>
        colors ? [colors[index * 4], colors[index * 4 + 1], colors[index * 4 + 2], colors[index * 4 + 3]] : [0, 0, 0, 0],
      updateTriggers: { getFillColor: colors }, // new array -> recolour
      pickable: true,
      autoHighlight: true,
      highlightColor: dark ? [233, 238, 245, 70] : [14, 23, 38, 50],
    }),
    // halo: makes 1 km gap cells visible at country zoom (light: solid rim, dark: soft glow)
    showGap
      ? new PolygonLayer<number>({
          id: "gap-glow",
          data: gapIndices,
          getPolygon: getQuad,
          filled: false,
          stroked: true,
          getLineColor: dark ? [255, 176, 32, 95] : [255, 176, 32, 210],
          lineWidthUnits: "pixels",
          getLineWidth: dark ? 8 : 4,
          lineJointRounded: true,
          updateTriggers: { getLineColor: dark, getLineWidth: dark },
        })
      : null,
    showGap
      ? new PolygonLayer<number>({
          id: "gap-cells",
          data: gapIndices,
          getPolygon: getQuad,
          filled: true,
          getFillColor: [255, 176, 32, dark ? 235 : 225],
          stroked: true,
          getLineColor: dark ? [255, 236, 200, 200] : [255, 255, 255, 230],
          lineWidthUnits: "pixels",
          getLineWidth: 1,
          updateTriggers: { getFillColor: dark, getLineColor: dark },
        })
      : null,
    marked && marked.length
      ? new PolygonLayer<number>({
          id: "marked",
          data: marked,
          getPolygon: getQuad,
          filled: false,
          stroked: true,
          getLineColor: dark ? [233, 238, 245, 235] : [14, 23, 38, 220],
          lineWidthUnits: "pixels",
          getLineWidth: 3,
          updateTriggers: { getLineColor: dark },
        })
      : null,
    selected !== null
      ? new PolygonLayer<number>({
          id: "selected",
          data: [selected],
          getPolygon: getQuad,
          filled: false,
          stroked: true,
          getLineColor: dark ? [18, 194, 168, 255] : [11, 143, 124, 255],
          lineWidthUnits: "pixels",
          getLineWidth: 3,
        })
      : null,
  ];

  return (
    <DeckGL
      viewState={viewState}
      onViewStateChange={({ viewState: v, interactionState }) => {
        if (interactionState?.isDragging || interactionState?.isZooming || interactionState?.isPanning) fitted.current = false;
        setViewState(constrain(v as MapViewState));
      }}
      controller={{ dragRotate: false, touchRotate: false, keyboard: true }}
      layers={layers}
      getCursor={({ isHovering, isDragging }) => (isDragging ? "grabbing" : isHovering ? "pointer" : "grab")}
      onHover={(info: PickingInfo) =>
        onHover(info.layer?.id === "cells" && info.index >= 0 ? { index: info.index, x: info.x, y: info.y } : null)
      }
      onClick={(info: PickingInfo) => onSelect(info.layer?.id === "cells" && info.index >= 0 ? info.index : null)}
    >
      {style && (
        <MapLibre
          key={style.provider}
          mapStyle={style.style}
          attributionControl={{ compact: true, customAttribution: style.attribution }}
          reuseMaps
        />
      )}
    </DeckGL>
  );
}
