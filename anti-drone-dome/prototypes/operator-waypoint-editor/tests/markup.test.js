import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");

test("every editable field has its input and readout target", () => {
  for (const axis of ["east", "north", "up", "yaw"]) {
    assert.match(html, new RegExp(`<input id="${axis}"[ >]`), `${axis} input is missing`);
    assert.match(html, new RegExp(`<strong id="read-${axis}"[ >]`), `${axis} readout is missing`);
  }
});

test("all interactive map geometry and controls exist", () => {
  for (const id of [
    "mission-map",
    "goal-path",
    "goal-ring",
    "goal-arrow",
    "goal-label",
    "goal-form",
    "commit-button",
    "cancel-button",
    "reset-button",
    "stale-toggle",
    "quiet-toggle",
    "form-message",
  ]) {
    assert.match(html, new RegExp(`id="${id}"`), `#${id} is missing`);
  }
});

test("swarm configuration and simulation controls exist", () => {
  for (const id of [
    "threat-profile", "apply-profile", "add-drone", "drone-configs",
    "comm-fault-toggle", "reacquire-toggle", "run-swarm", "reset-swarm", "swarm-map",
    "swarm-paths", "swarm-target", "swarm-drones", "swarm-message",
    "swarm-status", "swarm-time", "swarm-energy", "swarm-handoffs",
    "swarm-clamps", "swarm-comm-holds", "swarm-reacquire-events", "swarm-reacquired", "swarm-closest", "swarm-collisions", "swarm-aborted",
  ]) {
    assert.match(html, new RegExp(`id="${id}"`), `#${id} is missing`);
  }
});

test("prototype has a viewport and no remote runtime dependencies", () => {
  assert.match(html, /<meta name="viewport" content="width=device-width, initial-scale=1">/);
  assert.doesNotMatch(html, /(?:src|href)="https?:\/\//);
  assert.match(html, /<script type="module" src="\.\/src\/main\.js"><\/script>/);
});
