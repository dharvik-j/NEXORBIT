/**
 * The simulation clock.
 *
 * These exist because motion is unobservable in the harness this was built in:
 * the preview pane runs hidden, `requestAnimationFrame` is starved, and no
 * amount of looking at the page proves the world is moving. Testing the
 * arithmetic is the honest substitute.
 */
import { describe, expect, it } from "vitest";

import { advanceClock, MAX_FRAME_S } from "../sim/clock";

const DURATION = 10800; // the exported three-hour window

describe("simulation clock", () => {
  const FRAME = 1 / 60;

  it("advances by rate x real time", () => {
    expect(advanceClock(0, FRAME, 1, DURATION)).toBeCloseTo(FRAME, 9);
    expect(advanceClock(0, FRAME, 10, DURATION)).toBeCloseTo(FRAME * 10, 9);
    expect(advanceClock(100, 0.1, 2, DURATION)).toBeCloseTo(100.2, 9);
  });

  it("supports sub-real-time rates, which is how you watch a 14.8 km/s pass", () => {
    expect(advanceClock(0, 0.2, 0.1, DURATION)).toBeCloseTo(0.02, 9);
    expect(advanceClock(0, 0.2, 0.5, DURATION)).toBeCloseTo(0.1, 9);
  });

  it("never stops at the end of the window — it wraps", () => {
    // 0.2 s of real time at 10x is 2 s of scenario time, one second of which
    // is past the end, so it lands one second past the start.
    const t = advanceClock(DURATION - 1, 0.2, 10, DURATION);
    expect(t).toBeGreaterThanOrEqual(0);
    expect(t).toBeLessThan(DURATION);
    expect(t).toBeCloseTo(1, 6);
  });

  it("stays inside the window at every rate, from any start", () => {
    for (const speed of [0.1, 0.5, 1, 2, 5, 10, 50]) {
      let t = 0;
      for (let i = 0; i < 500; i++) {
        t = advanceClock(t, 1 / 60, speed, DURATION);
        expect(t).toBeGreaterThanOrEqual(0);
        expect(t).toBeLessThan(DURATION);
      }
    }
  });

  it("clamps a background-tab stall instead of teleporting the scene", () => {
    // 30 s away at 50x would be 1,500 scenario seconds in ONE frame. Every
    // object would jump. The clamp caps the step at MAX_FRAME_S of real time.
    const jumped = advanceClock(0, 30, 50, DURATION);
    expect(jumped).toBeCloseTo(MAX_FRAME_S * 50, 9);
    expect(jumped).toBeLessThan(20);
  });

  it("ignores a negative frame time", () => {
    expect(advanceClock(500, -5, 10, DURATION)).toBe(500);
    expect(advanceClock(500, 0, 10, DURATION)).toBe(500);
  });

  it("caps any frame longer than the clamp, however long the stall", () => {
    for (const stall of [0.3, 1, 5, 30, 600]) {
      expect(advanceClock(0, stall, 10, DURATION)).toBeCloseTo(
        MAX_FRAME_S * 10,
        9,
      );
    }
  });

  it("is pure — the same inputs always give the same answer", () => {
    const a = advanceClock(1234.5, 0.016, 5, DURATION);
    const b = advanceClock(1234.5, 0.016, 5, DURATION);
    expect(a).toBe(b);
  });

  it("runs forward without drifting off the grid over a long session", () => {
    // Ten simulated minutes at 60 fps, 10x. Must land where the maths says.
    let t = 0;
    const frames = 600;
    for (let i = 0; i < frames; i++) t = advanceClock(t, 1 / 60, 10, DURATION);
    expect(t).toBeCloseTo((frames / 60) * 10, 6);
  });

  it("handles a zero-length window by just counting up", () => {
    expect(advanceClock(5, 0.1, 1, 0)).toBeCloseTo(5.1, 9);
  });
});
