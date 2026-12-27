import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_GOAL,
  commitGoal,
  goalFromPoint,
  goalPath,
  projectGoal,
  validateGoal,
  yawMarker,
} from "../src/model.js";

test("default goal is valid and commits to a distinct object", () => {
  const result = commitGoal(DEFAULT_GOAL, { status: "TRACKING", age_s: 0.1 });
  assert.equal(result.accepted, true);
  assert.notEqual(result.goal, DEFAULT_GOAL);
  assert.deepEqual(result.goal, DEFAULT_GOAL);
});

test("nonfinite and out-of-range values are rejected", () => {
  assert.match(validateGoal({ ...DEFAULT_GOAL, east: NaN }), /finite/);
  assert.match(validateGoal({ ...DEFAULT_GOAL, north: 101 }), /between/);
  assert.match(validateGoal({ ...DEFAULT_GOAL, up: -1 }), /between/);
  assert.match(validateGoal({ ...DEFAULT_GOAL, yaw: 181 }), /between/);
});

test("stale mission state fails closed", () => {
  const result = commitGoal(DEFAULT_GOAL, { status: "TRACKING", age_s: 1.4 });
  assert.equal(result.accepted, false);
  assert.match(result.error, /stale/);
});

test("non-tracking or invalid mission state is rejected", () => {
  assert.equal(commitGoal(DEFAULT_GOAL, { status: "HOLD", age_s: 0.1 }).accepted, false);
  assert.equal(commitGoal(DEFAULT_GOAL, { status: "TRACKING", age_s: -1 }).accepted, false);
});

test("goal projection is deterministic and clamped", () => {
  assert.deepEqual(projectGoal(DEFAULT_GOAL, 800, 450), { x: 606.4, y: 165.85 });
  const corner = goalFromPoint(-100, 600);
  assert.deepEqual(corner, { east: -100, north: -100 });
  const opposite = goalFromPoint(1000, -100);
  assert.deepEqual(opposite, { east: 100, north: 100 });
});

test("path starts at interceptor and ends at goal", () => {
  const start = { x: 56, y: 394 };
  const goal = projectGoal(DEFAULT_GOAL);
  const path = goalPath(start, goal);
  assert.match(path, /^M 56\.0 394\.0 /);
  assert.match(path, /606\.4 165\.8$/);
});

test("yaw marker follows heading convention", () => {
  const goal = { x: 100, y: 100 };
  const east = yawMarker(goal, 0);
  assert.ok(east.x2 > goal.x);
  assert.equal(east.y2, goal.y);
  const north = yawMarker(goal, 90);
  assert.equal(north.x2, goal.x);
  assert.ok(north.y2 < goal.y);
});

test("map projection round trip preserves the goal", () => {
  const projected = projectGoal(DEFAULT_GOAL);
  const roundTrip = goalFromPoint(projected.x, projected.y);
  assert.deepEqual(roundTrip, { east: 60, north: 35 });
});
