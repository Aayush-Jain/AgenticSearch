/**
 * Single source of truth for the three-sentence landing page narrative,
 * scroll timeline windows, and 3D camera waypoints.
 */

export interface NarrativeBeat {
  id: "snippets" | "overflow" | "swarm";
  text: string;
  /** Scroll range [start, end] within normalized [0, 1] page progress */
  window: [number, number];
  /** Words highlighted with subtle tonal emphasis as scroll illuminates them */
  accentFromWordIndex?: number;
  accentTone?: "muted-warn" | "crisp-danger" | "luminous-swarm";
}

export const FULL_NARRATIVE_TEXT =
  "Standard enterprise AI grabs five plausible snippets and guesses—missing conflicting terms, buried footnotes, and superseded addenda. One context window runs out of room. Our swarm cross-checks every source before you decide.";

export const NARRATIVE_BEATS: readonly NarrativeBeat[] = [
  {
    id: "snippets",
    text: "Standard enterprise AI grabs five plausible snippets and guesses—missing conflicting terms, buried footnotes, and superseded addenda.",
    window: [0.0, 0.37],
    accentFromWordIndex: 8,
    accentTone: "muted-warn",
  },
  {
    id: "overflow",
    text: "One context window runs out of room.",
    window: [0.35, 0.68],
    accentFromWordIndex: 3,
    accentTone: "crisp-danger",
  },
  {
    id: "swarm",
    text: "Our swarm cross-checks every source before you decide.",
    window: [0.66, 1.0],
    accentFromWordIndex: 2,
    accentTone: "luminous-swarm",
  },
] as const;

export interface CameraWaypoint {
  position: [number, number, number];
  lookAt: [number, number, number];
}

export const CAMERA_WAYPOINTS: Record<NarrativeBeat["id"], CameraWaypoint> = {
  snippets: {
    position: [0.15, 0.1, 6.2],
    lookAt: [-0.85, 0.0, 0.0],
  },
  overflow: {
    position: [0.0, 0.0, 4.95],
    lookAt: [-0.65, 0.0, 0.0],
  },
  swarm: {
    position: [0.1, 0.06, 5.75],
    lookAt: [-0.8, 0.0, 0.0],
  },
};
