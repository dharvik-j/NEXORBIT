# Phase 5 — Active Debris Removal

## What this is, and is not

A **decision-support calculation**: which debris is worth removing first, and what
the orbital transfer would cost. It is **not a mission design** and does not claim
to represent a deployable spacecraft.

**Deliberately not modelled:** rendezvous phasing, capture mechanics, servicer
attitude control, docking loads, and the servicer's own conjunction exposure
during approach. Each would change the answer materially. Every ΔV below is the
**orbital transfer cost only**.

## Removal plan

Single retrograde impulse at apogee, lowering perigee to 250 km. One impulse
rather than a Hohmann pair: the goal is atmospheric capture, not circularisation,
so a second burn would waste ΔV. Apogee is where lowering perigee is cheapest.

Validated against vis-viva from first principles: 800 → 250 km costs **149.9 m/s**,
matching published figures for that transfer.

| NORAD | object | orbit | ΔV (m/s) | transfer |
|---|---|---|---|---|
| 90104 | R/B (LOW) | 480 km | 64.3 | 0.75 h |
| 90106 | DEFUNCT (GTO) | 600 km | 96.9 | 0.77 h |
| 90103 | DEBRIS FRAGMENT | 720 km | 128.5 | 0.79 h |
| 90102 | DEFUNCT SAT | 780 km | 143.9 | 0.79 h |
| 90101 | R/B UPPER STAGE | 850 km | 161.6 | 0.80 h |
| 90105 | DEBRIS (HIGH) | 1200 km | 245.7 | 0.85 h |

## Orbital lifetime

`estimated_lifetime_years` is a log-linear fit anchored on the conventional bands
(one decade per ~180 km of perigee):

| perigee | estimate |
|---|---|
| 200 km | 0.08 yr |
| 400 km | 1.0 yr |
| 600 km | 12.9 yr |
| 800 km | 166.8 yr |
| 1000 km | 2154 yr |

Ballistic coefficient and solar activity dominate the true answer and are **not
modelled**. This is a **ranking aid** and must never be quoted as a lifetime.

## Priority score

Transparent weighted sum of five bounded components, all returned alongside the
score. Weights are configurable; a learned prioritiser would have to beat this
baseline (brief §8).

| component | default weight | rationale |
|---|---|---|
| altitude congestion | 0.25 | fraction of the orbit inside the dense 700–1000 km band |
| lifetime | 0.20 | a long-lived object keeps generating collision opportunity |
| mass proxy | 0.20 | radar cross-section — the only public mass proxy |
| conjunction exposure | 0.20 | measured close-approach count |
| removal cost | 0.15 | inverted, so cheap removals rank higher |

**Missing data is neutral, never invented.** An object with no RCS gets 0.5, not a
guessed mass.

### Result

| rank | object | score | ΔV |
|---|---|---|---|
| 1 | R/B UPPER STAGE (850 km) | 0.772 | 161.6 m/s |
| 2 | DEFUNCT SAT (780 km) | 0.771 | 143.9 m/s |
| 3 | DEBRIS FRAGMENT (720 km) | 0.553 | 128.5 m/s |
| 4 | DEBRIS (HIGH, 1200 km) | 0.414 | 245.7 m/s |
| 5 | R/B (LOW, 480 km) | 0.337 | 64.3 m/s |
| 6 | DEFUNCT (GTO, 600 km) | 0.272 | 96.9 m/s |

**The cheapest target to remove ranks fifth.** That is the point of a
multi-component score: the low rocket body is cheap to deorbit but sits outside
the congested band and will decay on its own within a few years, so removing it
buys little. The score exposes that trade rather than hiding it behind one number.

## A dead branch this work removed

`deorbit_plan` originally carried an "infeasible: target perigee above apogee"
branch. Writing a test for it showed the branch is **unreachable**: it is only
reached when perigee > target, which already guarantees target < apogee since
apogee ≥ perigee. It was removed and replaced with a finiteness guard that is
actually reachable.

## Cascade foundation

`noack.simulation.scenarios.FragmentationModel` generates a fragment cloud so the
conjunction machinery can be exercised at scale. It is **explicitly not the NASA
standard breakup model** and says so. Fragment count and velocity spread are
labelled `SCENARIO_ASSUMPTION`. Any claim about real fragment yield or size
distribution needs the standard model and is out of scope.
