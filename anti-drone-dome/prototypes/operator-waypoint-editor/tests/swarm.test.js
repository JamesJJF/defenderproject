import test from "node:test";
import assert from "node:assert/strict";
import { projectSwarm, recommendSwarm, simulateSwarm } from "../src/swarm.js";

test("two-drone corner and pursuit succeeds with distinct laws and total energy", () => {
  const result = simulateSwarm(recommendSwarm("baseline-direct"), "baseline-direct");
  assert.equal(result.status, "INTERCEPTED");
  assert.equal(result.drones.length, 2);
  assert.equal(result.drones[0].law, "pd");
  assert.equal(result.drones[1].law, "early");
  assert.equal(result.drones[0].strategy, "corner");
  assert.equal(result.drones[1].strategy, "pursuit");
  assert.ok(result.total_energy_spent_j > 0);
  assert.ok(Math.abs(result.total_energy_spent_j - result.drones.reduce((sum, drone) => sum + drone.energy_spent_j, 0)) < 1e-9);
  assert.equal(result.collision_events, 0);
  assert.equal(result.hardware_actuation_authorized, false);
  assert.ok(result.frames.length > 1);
});

test("threat profiles produce different controller assignments", () => {
  assert.equal(recommendSwarm("crosswind-crossing")[0].law, "early");
  assert.equal(recommendSwarm("crosswind-crossing")[1].law, "pd");
  assert.equal(recommendSwarm("degraded-track")[0].law, "pd");
  assert.equal(recommendSwarm("agile-pop-up")[0].law, "pd");
});

test("co-located drones collision hold prevents intercept", () => {
  const drones = recommendSwarm("baseline-direct");
  drones[1].position = [...drones[0].position];
  const result = simulateSwarm(drones, "baseline-direct");
  assert.equal(result.status, "COLLISION_HOLD");
  assert.equal(result.collision_events, 1);
  assert.ok(result.closest_pair_distance_m < 1);
});

test("communication fault holds positions and emits counters", () => {
  const result = simulateSwarm(recommendSwarm("baseline-direct"), "baseline-direct", { faultSteps: [0, 1, 2] });
  assert.equal(result.comm_fault_holds, 3);
});

test("invalid configurations fail closed", () => {
  const missing = recommendSwarm("baseline-direct").slice(1);
  assert.equal(simulateSwarm(missing, "baseline-direct").status, "INVALID");
  const invalid = recommendSwarm("baseline-direct");
  invalid[0].law = "unknown";
  assert.equal(simulateSwarm(invalid, "baseline-direct").status, "INVALID");
  const noPrimary = recommendSwarm("baseline-direct");
  noPrimary[0].role = "reserve";
  noPrimary[1].role = "reserve";
  assert.equal(simulateSwarm(noPrimary, "baseline-direct").status, "INVALID");
});

test("reacquisition searches and recovers without duplicate events", () => {
  const result = simulateSwarm(recommendSwarm("baseline-direct"), "baseline-direct", { faultSteps: [0, 1], reacquire: true });
  assert.equal(result.reacquire_events, 1);
  assert.equal(result.reacquired, 1);
  assert.equal(result.reacquire_steps, 0);
});

test("reacquisition timeout fails closed", () => {
  const result = simulateSwarm(recommendSwarm("baseline-direct"), "baseline-direct", {
    faultSteps: [0, 1, 2], reacquire: true, reacquireTimeoutSteps: 2,
  });
  assert.equal(result.status, "REACQUIRE_FAILED");
  assert.equal(result.reacquired, 0);
});

test("reacquisition checks swept collisions between active drones", () => {
  const drones = recommendSwarm("baseline-direct");
  drones[1].role = "primary";
  drones[1].position = [0, 0];
  const result = simulateSwarm(drones, "baseline-direct", {
    faultSteps: [0], reacquire: true, maxSteps: 1,
  });
  assert.equal(result.status, "COLLISION_HOLD");
  assert.equal(result.collision_events, 1);
  assert.equal(result.closest_pair_distance_m, 0);
  assert.equal(result.hardware_actuation_authorized, false);
});

test("reacquisition applies non-collision separation constraints", () => {
  const drones = recommendSwarm("baseline-direct");
  drones[1].role = "primary";
  drones[1].position = [4, 0];
  const result = simulateSwarm(drones, "baseline-direct", {
    faultSteps: [0], reacquire: true, maxSteps: 1,
  });
  assert.equal(result.status, "TIMEOUT");
  assert.equal(result.collision_events, 0);
  assert.equal(result.deconfliction_clamps, 1);
  assert.ok(result.closest_pair_distance_m < 8);
});

test("a demoted reserve observes cooldown during multi-drone handoffs", () => {
  const drones = recommendSwarm("baseline-direct");
  drones[0].position = [200, 0];
  drones[0].velocity = [28, 0];
  drones[1].position = [400, 0];
  drones[1].velocity = [28, 0];
  drones[1].handoff_cooldown_s = 0.2;
  drones.push({ ...drones[1], drone_id: "CHARLIE", position: [600, 0] });
  const result = simulateSwarm(drones, "baseline-direct", { maxSteps: 82 });
  assert.equal(result.drones[1].handoffs, 1);
  assert.equal(result.drones[1].status, "STALLED");
  assert.equal(result.drones[2].handoffs, 1);
  assert.equal(result.drones[2].active, true);
});

test("handoff cooldown configuration must be finite and positive", () => {
  const drones = recommendSwarm("baseline-direct");
  drones[1].handoff_cooldown_s = Number.NaN;
  assert.equal(simulateSwarm(drones, "baseline-direct").status, "INVALID");
});

test("projection is deterministic", () => {
  assert.deepEqual(projectSwarm([0, 0]), [400, 225]);
});
