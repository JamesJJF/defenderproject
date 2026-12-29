export const SWARM_PROFILES = Object.freeze({
  "baseline-direct": { position: [100, 0], velocity: [-2, 0], acceleration: [0, 0], confidence: 1, crosswind: 0, evasion: 0 },
  "crosswind-crossing": { position: [120, 0], velocity: [-10, 10], acceleration: [0, 0], confidence: 0.95, crosswind: 11, evasion: 7 },
  "degraded-track": { position: [90, 10], velocity: [-4, 2], acceleration: [0, 0], confidence: 0.45, crosswind: 3, evasion: 4 },
  "agile-pop-up": { position: [85, 15], velocity: [-7, 6], acceleration: [1, -0.5], confidence: 0.8, crosswind: 5, evasion: 15 },
});

const COOLDOWN_EPSILON_S = 1e-9;

const clampVector = (vector, limit) => {
  const magnitude = Math.hypot(...vector);
  return magnitude > limit ? vector.map((value) => value * limit / magnitude) : vector;
};

export function recommendSwarm(profileName) {
  const threat = SWARM_PROFILES[profileName];
  if (!threat) throw new Error("Unknown threat profile");
  const laws = threat.crosswind >= 7 && threat.confidence >= 0.65
    ? ["early", "pd"]
    : threat.evasion >= 8 || threat.confidence < 0.65
      ? ["pd", "pd"]
      : ["pd", "early"];
  return [
    { drone_id: "ALPHA", role: "primary", law: laws[0], strategy: "corner", position: [0, 0], velocity: [0, 0], max_speed: 28, max_accel: 14, energy_budget: 18000, handoff_cooldown_s: 2 },
    { drone_id: "BRAVO", role: "reserve", law: laws[1], strategy: "pursuit", position: [0, 20], velocity: [0, 0], max_speed: 28, max_accel: 14, energy_budget: 18000, handoff_cooldown_s: 2 },
  ];
}

function validateDrone(config) {
  if (!config || !config.drone_id) return "Drone ID is required";
  if (!["primary", "reserve"].includes(config.role)) return `${config.drone_id}: role must be primary or reserve`;
  if (!["pd", "zem", "early"].includes(config.law)) return `${config.drone_id}: unsupported law`;
  if (!["pursuit", "corner"].includes(config.strategy)) return `${config.drone_id}: unsupported strategy`;
  for (const key of ["max_speed", "max_accel", "energy_budget", "handoff_cooldown_s"]) {
    if (!Number.isFinite(config[key]) || config[key] <= 0) return `${config.drone_id}: ${key} must be positive`;
  }
  for (const value of [...config.position, ...config.velocity]) {
    if (!Number.isFinite(value)) return `${config.drone_id}: position and velocity must be finite`;
  }
  return null;
}

function acceleration(state, target, threat) {
  const config = state.config;
  const aim = target.position.map((value, index) => value + target.velocity[index] * (config.strategy === "corner" ? 1 : 0));
  const r = aim.map((value, index) => value - state.position[index]);
  const range = Math.hypot(...r);
  if (range < 1e-9) return [0, 0];
  const rHat = r.map((value) => value / range);
  const vRel = target.velocity.map((value, index) => value - state.velocity[index]);
  let law = config.law;
  if (law === "early") {
    const closing = -(rHat[0] * vRel[0] + rHat[1] * vRel[1]);
    const losRate = Math.abs(r[0] * vRel[1] - r[1] * vRel[0]) / Math.max(range * range, 1e-9);
    law = range <= 100 && closing >= 5 && losRate >= 2 * Math.PI / 180 && threat.confidence >= 0.65 ? "zem" : "pd";
  }
  if (law === "zem") {
    const closing = Math.max(-(rHat[0] * vRel[0] + rHat[1] * vRel[1]), 0.1);
    const tGo = Math.min(6, Math.max(0.06, range / Math.max(closing, 1)));
    const zem = r.map((value, index) => value + vRel[index] * tGo + 0.5 * threat.acceleration[index] * tGo * tGo);
    return clampVector(zem.map((value, index) => threat.acceleration[index] + 3 * value / (tGo * tGo)), config.max_accel);
  }
  const desiredSpeed = Math.min(config.max_speed, range);
  return clampVector(rHat.map((value, index) => 3 * (value * desiredSpeed - state.velocity[index])), config.max_accel);
}

function sweptDistance(a0, a1, b0, b1) {
  const da = a1.map((value, index) => value - a0[index]);
  const db = b1.map((value, index) => value - b0[index]);
  const relative = da.map((value, index) => value - db[index]);
  const denominator = relative[0] ** 2 + relative[1] ** 2;
  const fraction = denominator <= 1e-12 ? 0 : Math.min(1, Math.max(0, ((b0[0] - a0[0]) * relative[0] + (b0[1] - a0[1]) * relative[1]) / denominator));
  return Math.hypot((a0[0] + fraction * da[0]) - (b0[0] + fraction * db[0]), (a0[1] + fraction * da[1]) - (b0[1] + fraction * db[1]));
}

function applySeparation(states, result) {
  for (let leftIndex = 0; leftIndex < states.length; leftIndex += 1) {
    for (let rightIndex = leftIndex + 1; rightIndex < states.length; rightIndex += 1) {
      const left = states[leftIndex];
      const right = states[rightIndex];
      const distance = sweptDistance(left.previousPosition, left.position, right.previousPosition, right.position);
      result.closest_pair_distance_m = Math.min(result.closest_pair_distance_m, distance);
      if (distance < 8) {
        result.deconfliction_clamps += 1;
        if (distance < 1) {
          result.collision_events += 1;
          result.status = "COLLISION_HOLD";
          return false;
        }
        const separation = left.position.map((value, index) => value - right.position[index]);
        const norm = Math.hypot(...separation);
        if (norm > 1e-9) {
          left.position = left.position.map((value, index) => value + separation[index] / norm * 0.5);
          right.position = right.position.map((value, index) => value - separation[index] / norm * 0.5);
        }
      }
    }
  }
  return true;
}

function demoteDrone(state, status, result) {
  state.active = false;
  state.status = status;
  state.cooldown = state.config.handoff_cooldown_s;
  result.aborted_drones += 1;
}

function reacquireSearch(states, target, result, dt) {
  if (!result.reacquireActive) {
    result.reacquireActive = true;
    result.reacquire_steps = 0;
    result.reacquire_events += 1;
  }
  result.reacquire_steps += 1;
  result.comm_fault_holds += 1;
  if (result.reacquire_steps > result.reacquire_timeout_steps) {
    result.status = "REACQUIRE_FAILED";
    return;
  }
  for (const state of states) state.previousPosition = [...state.position];
  for (const [index, state] of states.entries()) {
    if (!state.active) continue;
    state.status = "REACQUIRE";
    state.mode = "REACQUIRE";
    const angle = result.reacquire_steps * 0.35 + index * Math.PI;
    const radius = Math.min(5 + 0.5 * result.reacquire_steps, 30 + 5 * index);
    const aim = target.position.map((value, axis) => value + (axis === 0 ? Math.cos(angle) : Math.sin(angle)) * radius);
    const delta = aim.map((value, axis) => value - state.position[axis]);
    const distance = Math.hypot(...delta);
    if (distance > 1e-9) {
      const desired = delta.map((value) => value / distance * state.config.max_speed);
      state.velocity = clampVector(desired.map((value, index) => 3 * (value - state.velocity[index])), state.config.max_accel);
    }
    state.position = state.position.map((value, axis) => value + state.velocity[axis] * dt);
    const energy = (0.15 + 0.85 * Math.hypot(...state.velocity) / state.config.max_speed) * dt;
    state.energy += energy;
    result.total_energy_spent_j += energy;
    state.path.push([...state.position]);
  }
  if (!applySeparation(states, result)) return;
  result.time_s += dt;
}

export function simulateSwarm(configs, profileName, { faultSteps = [], maxSteps = 2400, dt = 0.05, reacquire = false, reacquireTimeoutSteps = 200 } = {}) {
  const threatProfile = SWARM_PROFILES[profileName];
  if (!threatProfile) throw new Error("Unknown threat profile");
  for (const config of configs) {
    const invalid = validateDrone(config);
    if (invalid) return { status: "INVALID", error: invalid, frames: [] };
  }
  if (configs.length < 2 || configs.length > 4) return { status: "INVALID", error: "Two to four drones are required", frames: [] };
  if (!configs.some((config) => config.role === "primary")) return { status: "INVALID", error: "At least one primary drone is required", frames: [] };
  const target = {
    position: [...threatProfile.position],
    velocity: [...threatProfile.velocity],
    acceleration: [...threatProfile.acceleration],
  };
  const states = configs.map((config) => ({
    config,
    position: [...config.position],
    previousPosition: [...config.position],
    velocity: [...config.velocity],
    energy: 0,
    active: config.role === "primary",
    status: config.role === "primary" ? "PURSUING" : "STANDBY",
    mode: "PD_FALLBACK",
    stallSteps: 0,
    cooldown: 0,
    handoffs: 0,
    path: [[...config.position]],
  }));
  const result = {
    schema: "aegis.swarm-mission.v1",
    status: "RUNNING",
    time_s: 0,
    total_energy_spent_j: 0,
    handoff_events: 0,
    deconfliction_clamps: 0,
    comm_fault_holds: 0,
    aborted_drones: 0,
    closest_pair_distance_m: Infinity,
    collision_events: 0,
    reacquireActive: false,
    reacquire_events: 0,
    reacquired: 0,
    reacquire_steps: 0,
    reacquire_timeout_steps: reacquireTimeoutSteps,
    frames: [],
  };
  const recordFrame = () => {
    if (result.frames.length >= 120) return;
    result.frames.push({
      time_s: result.time_s,
      target: [...target.position],
      drones: states.map((state) => ({ id: state.config.drone_id, position: [...state.position], active: state.active, status: state.status, law: state.config.law, strategy: state.config.strategy, energy: state.energy })),
    });
  };
  recordFrame();
  for (let step = 0; step < maxSteps && result.status === "RUNNING"; step += 1) {
    if (faultSteps.includes(step)) {
      if (reacquire) {
        reacquireSearch(states, target, result, dt);
      } else {
        result.comm_fault_holds += 1;
        for (const state of states) {
          state.mode = "PD_FALLBACK";
          state.status = "COMM_HOLD";
        }
        result.time_s += dt;
      }
      if (step % 20 === 0) recordFrame();
      continue;
    }
    if (result.reacquireActive) {
      result.reacquired += 1;
      result.reacquireActive = false;
      result.reacquire_steps = 0;
    }
    target.position = target.position.map((value, index) => value + target.velocity[index] * dt);
    target.velocity = target.velocity.map((value, index) => value + target.acceleration[index] * dt);
    for (const state of states) if (state.active) state.status = "PURSUING";
    const primary = states.find((state) => state.active);
    if (!primary) {
      const reserve = states.find((state) => state.config.role === "reserve" && !state.active && state.cooldown <= COOLDOWN_EPSILON_S && state.energy < state.config.energy_budget);
      if (reserve) {
        reserve.active = true;
        reserve.status = "PURSUING";
        reserve.mode = "PD_FALLBACK";
        reserve.stallSteps = 0;
        reserve.cooldown = 0;
        reserve.handoffs += 1;
        result.handoff_events += 1;
      }
    } else {
      const aim = target.position.map((value, index) => value + target.velocity[index] * (primary.config.strategy === "corner" ? 1 : 0));
      const progress = Math.hypot(...aim.map((value, index) => value - primary.position[index])) < Math.hypot(...aim.map((value, index) => value - primary.previousPosition[index]));
      primary.stallSteps = progress ? 0 : primary.stallSteps + 1;
      if (primary.stallSteps >= 40) demoteDrone(primary, "STALLED", result);
    }
    for (const state of states) {
      state.cooldown = Math.max(0, state.cooldown - dt);
      state.previousPosition = [...state.position];
      if (!state.active) continue;
      const acc = acceleration(state, target, threatProfile);
      state.velocity = clampVector(state.velocity.map((value, index) => value + acc[index] * dt), state.config.max_speed);
      state.position = state.position.map((value, index) => value + state.velocity[index] * dt);
      const energy = (0.15 + 0.85 * Math.hypot(...acc) / state.config.max_accel) * dt;
      state.energy += energy;
      result.total_energy_spent_j += energy;
      if (state.energy >= state.config.energy_budget) demoteDrone(state, "ENERGY_EXHAUSTED", result);
      state.path.push([...state.position]);
    }
    if (!applySeparation(states, result)) break;
    for (const state of states) {
      if (state.active && Math.hypot(...target.position.map((value, index) => value - state.position[index])) <= 1) {
        state.status = "INTERCEPTED";
        result.status = "INTERCEPTED";
        break;
      }
    }
    result.time_s += dt;
    if (step % 20 === 0) recordFrame();
  }
  if (result.status === "RUNNING") result.status = "TIMEOUT";
  recordFrame();
  result.drones = states.map((state) => ({
    drone_id: state.config.drone_id,
    role: state.config.role,
    law: state.config.law,
    strategy: state.config.strategy,
    active: state.active,
    status: state.status,
    mode: state.mode,
    position_m: [...state.position],
    velocity_mps: [...state.velocity],
    energy_spent_j: state.energy,
    handoffs: state.handoffs,
    path: state.path,
  }));
  result.target_position_m = [...target.position];
  result.hardware_actuation_authorized = false;
  return result;
}

export function projectSwarm(point, width = 800, height = 450) {
  const margin = 56;
  return [
    margin + ((point[0] + 150) / 300) * (width - 2 * margin),
    height - margin - ((point[1] + 100) / 200) * (height - 2 * margin),
  ];
}
