# NEXORBIT

### Next Gen Orbit — Real Time Orbital Intelligence & Remediation Platform

NEXORBIT is a real time 3D orbital simulation platform built to study and predict collision risks in Low Earth Orbit (LEO). It combines orbital mechanics, machine learning, collision probability analysis and trajectory optimization into a single simulation environment.

The goal is simple: **track what is happening in orbit, identify what could go wrong, and simulate how it could be avoided.**

---

## Overview

Low Earth Orbit is becoming increasingly crowded with satellites, rocket bodies and fragments of space debris. A single high energy collision can create thousands of additional fragments, increasing the probability of further collisions and potentially leading to a cascading debris event commonly associated with the Kessler Syndrome.

Most tracking systems focus primarily on determining where an object is.

NEXORBIT focuses on the next step:

> **What happens if two objects interact, how risky is the encounter, and what could be done about it?**

The platform continuously processes orbital data, propagates object trajectories, identifies potential conjunctions and evaluates collision risk. When a high-risk scenario is detected, the remediation layer can simulate alternative trajectories and calculate the required orbital manoeuvres.

---

# System Architecture

NEXORBIT is divided into independent layers so that orbital mechanics, machine learning, optimization and visualization can evolve without having to rebuild the entire system.

```
                         ┌─────────────────────────┐
                         │     ORBITAL DATA        │
                         │ TLE / NORAD / Space-Track│
                         └────────────┬────────────┘
                                      │
                                      ▼
                         ┌─────────────────────────┐
                         │     DATA INGESTION      │
                         │ Validation / Normalizing│
                         └────────────┬────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────┐
                    │       ORBITAL PROPAGATION        │
                    │       SGP4 / SDP4 + J2           │
                    └────────────────┬────────────────┘
                                     │
                                     ▼
                    ┌─────────────────────────────────┐
                    │      CONJUNCTION ENGINE         │
                    │ Distance / Relative State / Pc  │
                    └───────────────┬─────────────────┘
                                    │
                         ┌──────────┴──────────┐
                         ▼                     ▼
              ┌───────────────────┐   ┌──────────────────┐
              │   RISK / GNN      │   │ MONTE CARLO      │
              │   RISK GRAPH      │   │ COLLISION MODEL  │
              └─────────┬─────────┘   └────────┬─────────┘
                        │                      │
                        └──────────┬───────────┘
                                   ▼
                       ┌────────────────────────┐
                       │   REMEDIATION ENGINE   │
                       │ Lambert + Δv Optimizer │
                       └────────────┬───────────┘
                                    │
                                    ▼
                       ┌────────────────────────┐
                       │   SIMULATION ENGINE    │
                       │ WASM / Web Workers     │
                       └────────────┬───────────┘
                                    │
                                    ▼
                       ┌────────────────────────┐
                       │    NEXORBIT 3D UI      │
                       │ WebGPU / Real-Time     │
                       └────────────────────────┘
```

### Design principle

The system follows a **physics-first architecture**.

Machine learning is not used to replace orbital mechanics. Deterministic orbital propagation and collision calculations provide the physical foundation, while the ML layer is used to identify relationships and prioritize risk across large numbers of orbital objects.

This keeps the system interpretable and gives the ML components meaningful physical inputs.

---

# Core Pipeline

## 1. Orbital Data Ingestion

NEXORBIT accepts orbital information from publicly available tracking sources such as NORAD/Space-Track TLE data.

Incoming data passes through validation and normalization before entering the simulation pipeline.

The ingestion layer handles:

* TLE parsing
* Object identification
* Epoch validation
* Duplicate detection
* Data normalization
* Update handling
* Invalid/stale record filtering

The rest of the system works with a consistent internal orbital-object representation rather than directly depending on the source format.

---

## 2. Orbital Propagation

The orbital propagation layer determines where an object will be at a given time.

NEXORBIT uses **SGP4/SDP4 propagation**, with relevant perturbation modelling including the Earth's J2 gravitational harmonic.

The propagation engine produces the object's:

* Position
* Velocity
* Orbital state
* Future trajectory
* Time-dependent orbital parameters

This layer is intentionally separated from the ML system.

The ML model does not decide where a satellite physically moves.

---

## 3. Conjunction Detection

Once trajectories are propagated, NEXORBIT searches for objects that could approach one another.

For a potential conjunction, the system evaluates:

* Relative position
* Relative velocity
* Closest approach distance
* Time of closest approach
* Miss distance
* Encounter geometry

Potential encounters are then passed to the collision-risk layer.

---

# Collision Risk Analysis

## Monte Carlo Collision Probability

A predicted close approach does not automatically mean a collision.

Orbital state uncertainty, covariance and encounter geometry have to be considered.

NEXORBIT uses Monte Carlo sampling to simulate variations around the predicted states and estimate the probability of collision.

The result is represented as a **Probability of Collision (Pc)** rather than relying only on minimum distance.

```
Predicted States
       │
       ▼
Uncertainty Model
       │
       ▼
Random State Samples
       │
       ▼
Trajectory Propagation
       │
       ▼
Collision / No Collision
       │
       ▼
   Pc Estimate

```


This allows the platform to distinguish between:

**close but relatively safe**

and

**statistically dangerous encounters.**

---

# Dynamic Orbital Risk Graph

Thousands of orbital objects create a problem that is difficult to represent as isolated satellite-to-satellite comparisons.

NEXORBIT models the orbital environment as a dynamic graph.

```
Nodes
─────
Satellites
Debris
Rocket Bodies
Other Tracked Objects

Edges
─────
Potential Conjunctions
Relative Geometry
Distance
Velocity
Collision Risk
```

The graph changes as objects move and new conjunctions appear.

A **Graph Neural Network (GNN)** operates on this dynamic representation to identify patterns in the orbital environment and produce risk information that can be used to prioritize potentially dangerous interactions.

The GNN is therefore an additional intelligence layer over the physics-based simulation rather than a replacement for it.

---

# Remediation & Trajectory Optimization

When a conjunction reaches a critical risk level, NEXORBIT can move from prediction to simulation of possible remediation strategies.

The remediation engine evaluates alternative trajectories using orbital transfer calculations.

### Lambert Targeting

Lambert's problem is used to determine a transfer trajectory between two orbital states over a specified time interval.

This provides the basis for generating candidate manoeuvres.

### Δv Optimization

Candidate trajectories are evaluated based on the required change in velocity.

The optimizer considers:

* Required Δv
* Transfer time
* Number of impulses
* Miss distance
* Target encounter geometry
* Constraint violations

The objective is not simply to find *a* trajectory.

It is to find a trajectory that provides an effective avoidance/interception result while minimizing manoeuvre cost under the simulation constraints.

---

# Real-Time Simulation

Running orbital calculations directly in the browser can become expensive when hundreds or thousands of objects are being updated simultaneously.

NEXORBIT therefore separates the simulation workload from the rendering layer.

```
                Main Thread
                    │
              User Interface
                    │
                    ▼
             Web Worker Pool
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
     Orbital Physics      Risk Updates
          │                   │
          └─────────┬─────────┘
                    ▼
                  WASM
                    │
                    ▼
              Simulation State
                    │
                    ▼
                 WebGPU
                    │
                    ▼
                3D Scene
```

Performance heavy orbital calculations can be compiled to **WebAssembly (Wasm)** and executed through Web Workers so that simulation workloads do not unnecessarily block the user interface.

The rendering layer uses **WebGPU** to handle the large number of objects required by the orbital environment.

The target is a responsive **60 FPS visualization**, while computational workloads remain isolated from the rendering loop.

---

# 3D Visualization

The frontend provides a live representation of the orbital environment rather than displaying collision analysis as static tables.

The visualization includes:

* Earth
* Satellite orbits
* Debris objects
* Orbital trajectories
* Conjunction indicators
* Closest approach points
* Collision trajectories
* Predicted impact paths
* Remediation trajectories
* Risk information

A high-risk conjunction can therefore be followed visually from the initial orbital state through the predicted encounter and into the simulated remediation scenario.

---

# End-to-End Flow

```text
TLE DATA
   │
   ▼
INGEST + VALIDATE
   │
   ▼
SGP4 / SDP4 PROPAGATION
   │
   ▼
TRAJECTORY GENERATION
   │
   ▼
CONJUNCTION SEARCH
   │
   ▼
RELATIVE STATE ANALYSIS
   │
   ├───────────────┐
   ▼               ▼
MONTE CARLO       RISK GRAPH
   │               │
   ▼               ▼
Pc ESTIMATION     GNN RISK
   │               │
   └───────┬───────┘
           ▼
     RISK CLASSIFICATION
           │
           ▼
    CRITICAL CONJUNCTION?
        /           \
      NO             YES
      │               │
      ▼               ▼
 Continue         LAMBERT TARGETING
 Monitoring            │
                       ▼
                 Δv OPTIMIZATION
                       │
                       ▼
                REMEDIATION PATH
                       │
                       ▼
                3D SIMULATION
                       │
                       ▼
                  VISUAL OUTPUT
```

---

# Technology Stack

| Layer                      | Technology                     |
| -------------------------- | ------------------------------ |
| Orbital Data               | NORAD / Space-Track TLE        |
| Orbital Propagation        | SGP4 / SDP4                    |
| Perturbation Modelling     | J2                             |
| Collision Analysis         | Monte Carlo                    |
| Machine Learning           | Graph Neural Networks          |
| Trajectory Planning        | Lambert Solver                 |
| Optimization               | Multi-impulse Δv optimization  |
| High Performance Computing | WebAssembly                    |
| Parallel Processing        | Web Workers                    |
| Rendering                  | WebGPU                         |
| Visualization              | Real-time 3D                   |
| Backend                    | Modular API architecture       |
| Frontend                   | Web-based simulation interface |

---

# Repository Structure

```
NEXORBIT/
│
├── backend/
│   ├── api/
│   ├── ingestion/
│   └── services/
│
├── orbital/
│   ├── propagation/
│   ├── coordinates/
│   ├── perturbations/
│   └── conjunction/
│
├── ml/
│   ├── graph/
│   ├── models/
│   ├── training/
│   └── inference/
│
├── risk/
│   ├── monte_carlo/
│   ├── probability/
│   └── classification/
│
├── remediation/
│   ├── lambert/
│   ├── optimization/
│   └── trajectories/
│
├── simulation/
│   ├── wasm/
│   ├── workers/
│   └── engine/
│
├── frontend/
│   ├── components/
│   ├── visualization/
│   ├── webgpu/
│   └── state/
│
├── tests/
│   ├── orbital/
│   ├── risk/
│   ├── ml/
│   └── remediation/
│
├── docs/
│   ├── architecture/
│   ├── methodology/
│   └── experiments/
│
└── README.md
```

> The exact implementation structure may evolve as individual modules are developed. The separation above reflects the intended system boundaries rather than forcing every component into a single application.

---

# Engineering Principles

### Physics before prediction

Orbital mechanics provides the ground truth for the simulation. ML augments the analysis instead of replacing physical models.

### Modular by design

Data ingestion, propagation, risk analysis, ML, optimization and visualization remain independently testable.

### Don't rebuild existing systems

NEXORBIT uses established orbital algorithms and libraries wherever they are appropriate.

The project focuses engineering effort on the parts that actually add value: orchestration, risk modelling, graph based analysis, remediation optimization and real time visualization.

### Simulation before deployment

The remediation system generates and evaluates simulated trajectories. It is not intended to directly control spacecraft.

### Performance is part of the architecture

Real-time visualization is not treated as an afterthought. WASM, Web Workers and WebGPU are used to keep computational workloads separate from the rendering pipeline.

---

# Validation & Testing

Because the system combines physics, ML and optimization, individual components are validated independently before being used together.

Examples include:

* Comparing propagation results against reference implementations
* Testing coordinate transformations
* Verifying closest approach calculations
* Checking Monte Carlo convergence
* Evaluating GNN predictions on held out orbital scenarios
* Validating Lambert transfer solutions
* Checking Δv calculations
* Testing remediation trajectories against collision constraints
* Measuring simulation and rendering performance

The final system is only as reliable as its weakest layer, so testing is performed throughout the pipeline rather than only at the frontend.

---

# What Makes NEXORBIT Different?

NEXORBIT is not intended to be another orbital visualizer.

The project connects several traditionally separate stages:

**Tracking → Propagation → Conjunction Detection → Risk Prediction → Collision Probability → Remediation → Visualization**

Instead of stopping at:

> "These two objects are going to get close."

NEXORBIT attempts to answer:

> **"How dangerous is the encounter, why is it dangerous, and what could a possible remediation trajectory look like?"**

That end-to-end connection is the core idea behind the platform.

---

# Current Development Focus

The project is being developed incrementally, with each subsystem validated before being connected to the next.

Current priorities include:

* Reliable orbital propagation
* Conjunction detection
* Collision probability estimation
* Dynamic orbital graph construction
* GNN risk modelling
* Lambert based trajectory generation
* Δv optimization
* High performance browser simulation
* Real time 3D visualization

External integrations and additional data sources can be added on top of the core architecture without restructuring the underlying simulation engine.

---

# Disclaimer

NEXORBIT is an academic/research simulation platform.

The orbital predictions, collision probabilities and trajectory recommendations generated by the system are simulation outputs and should not be treated as operational spacecraft commands or safety-critical flight guidance.

---

## NEXORBIT

**Next Gen Orbit**

*Predict the encounter. Understand the risk. Simulate the response.*

