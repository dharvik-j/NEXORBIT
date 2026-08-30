/**
 * The simulation clock.
 *
 * Extracted from the render loop so it can be tested without a browser. The
 * environment this was developed in runs the preview pane hidden, which starves
 * `requestAnimationFrame` entirely — motion is unobservable there, so the only
 * honest way to verify the clock is to test the arithmetic directly.
 */

/**
 * Largest real-time step the clock will honour, in seconds.
 *
 * `requestAnimationFrame` stops in a background tab and delivers one enormous
 * `dt` on return. Unclamped, at 50x that is a jump of hundreds of scenario
 * seconds in a single frame, and every object in the scene teleports — the
 * exact artefact this whole upgrade exists to remove. Clamping trades a small
 * loss of elapsed time for continuity, which is the right trade for a view
 * whose job is to look continuous.
 */
export const MAX_FRAME_S = 0.25;

/**
 * Advance the scenario clock by one frame.
 *
 * WRAPS at the end of the exported window rather than stopping. The bundle
 * holds three hours of states; halting there would leave a frozen Earth on
 * screen, which is worse than repeating. Callers show the wrap in the HUD.
 */
export function advanceClock(
  t: number,
  realDtS: number,
  speed: number,
  durationS: number,
): number {
  const dt = Math.min(Math.max(realDtS, 0), MAX_FRAME_S);
  const next = t + dt * speed;
  if (!(durationS > 0)) return next;
  return ((next % durationS) + durationS) % durationS;
}

/** Simulation seconds covered per real second at a given rate. */
export function scenarioRate(speed: number): number {
  return speed;
}
