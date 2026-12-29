import {
  DEFAULT_GOAL,
  commitGoal,
  goalFromPoint,
  goalPath,
  projectGoal,
  validateGoal,
  yawMarker,
} from "./model.js";
import { projectSwarm, recommendSwarm, simulateSwarm } from "./swarm.js";

const fields = ["east", "north", "up", "yaw"];
const form = document.querySelector("#goal-form");
const map = document.querySelector("#mission-map");
const message = document.querySelector("#form-message");
const commitButton = document.querySelector("#commit-button");
const ageValue = document.querySelector("#age-value");
const prototypeBadge = document.querySelector("#prototype-badge");
let draft = { ...DEFAULT_GOAL };
let committedGoal = null;
let committed = false;

function setMessage(kind, text) {
  message.className = kind;
  message.textContent = text;
}

function readDraft() {
  for (const axis of fields) draft[axis] = document.querySelector(`#${axis}`).valueAsNumber;
}

function render() {
  readDraft();
  for (const axis of fields) {
    document.querySelector(`#read-${axis}`).textContent = `${draft[axis]}${axis === "yaw" ? "°" : " m"}`;
  }
  if (validateGoal(draft)) return;
  const start = { x: 56, y: 394 };
  const point = projectGoal(draft);
  document.querySelector("#goal-path").setAttribute("d", goalPath(start, point));
  for (const id of ["#goal-ring", "#goal-arrow", "#goal-label"]) {
    const element = document.querySelector(id);
    if (id === "#goal-ring") {
      element.setAttribute("cx", point.x);
      element.setAttribute("cy", point.y);
    } else if (id === "#goal-label") {
      element.setAttribute("x", Math.min(point.x + 18, 716));
      element.setAttribute("y", Math.max(point.y - 18, 28));
      element.textContent = `GOAL ${draft.yaw}°`;
    } else {
      const end = yawMarker(point, draft.yaw);
      element.setAttribute("x1", point.x);
      element.setAttribute("y1", point.y);
      element.setAttribute("x2", end.x2);
      element.setAttribute("y2", end.y2);
    }
  }
  commitButton.disabled = committed;
}

form.addEventListener("input", () => {
  committed = false;
  setMessage("", "");
  render();
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  readDraft();
  const mission = {
    status: document.querySelector("#state-value").textContent,
    age_s: document.querySelector("#stale-toggle").checked ? 1.4 : 0.1,
  };
  const result = commitGoal(draft, mission);
  if (!result.accepted) {
    setMessage("error", result.error);
    return;
  }
  committedGoal = { ...result.goal };
  committed = true;
  setMessage("success", "Waypoint committed locally. No command was sent.");
  render();
});

document.querySelector("#cancel-button").addEventListener("click", () => {
  draft = committedGoal ? { ...committedGoal } : { ...DEFAULT_GOAL };
  committed = false;
  for (const axis of fields) document.querySelector(`#${axis}`).value = draft[axis];
  setMessage("", "");
  render();
});

document.querySelector("#reset-button").addEventListener("click", () => {
  draft = { ...DEFAULT_GOAL };
  committedGoal = null;
  committed = false;
  for (const axis of fields) document.querySelector(`#${axis}`).value = draft[axis];
  document.querySelector("#stale-toggle").checked = false;
  document.querySelector("#quiet-toggle").checked = false;
  document.body.classList.remove("quiet");
  document.querySelector("#stale-toggle").dispatchEvent(new Event("change"));
  setMessage("", "");
  render();
});

map.addEventListener("click", (event) => {
  const point = map.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  const local = point.matrixTransform(map.getScreenCTM().inverse());
  const goal = goalFromPoint(local.x, local.y);
  draft.east = goal.east;
  draft.north = goal.north;
  for (const axis of fields) document.querySelector(`#${axis}`).value = draft[axis];
  committed = false;
  setMessage("", "");
  render();
});

map.addEventListener("keydown", (event) => {
  const adjustments = {
    ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1],
  };
  if (!(event.key in adjustments)) return;
  event.preventDefault();
  const [eastDelta, northDelta] = adjustments[event.key];
  draft.east += eastDelta;
  draft.north += northDelta;
  for (const axis of fields) document.querySelector(`#${axis}`).value = draft[axis];
  committed = false;
  setMessage("", "");
  render();
});

document.querySelector("#stale-toggle").addEventListener("change", (event) => {
  const stale = event.target.checked;
  ageValue.textContent = `${stale ? 1.4 : 0.1} s`;
  prototypeBadge.classList.toggle("warn", stale);
});

document.querySelector("#quiet-toggle").addEventListener("change", (event) => {
  document.body.classList.toggle("quiet", event.target.checked);
});

render();


const swarmProfile = document.querySelector("#threat-profile");
const droneConfigs = document.querySelector("#drone-configs");
const swarmMessage = document.querySelector("#swarm-message");
const runSwarmButton = document.querySelector("#run-swarm");
const swarmColors = ["#41c7ad", "#f0b35c", "#8eb5ff", "#e58bb5"];
const droneNames = ["ALPHA", "BRAVO", "CHARLIE", "DELTA"];
let swarmDrones = recommendSwarm(swarmProfile.value);
let swarmTimer = null;
let swarmResult = null;

function swarmMessageSet(kind, text) {
  swarmMessage.className = kind;
  swarmMessage.textContent = text;
}

function makeSelect(label, values, selected, onChange) {
  const select = document.createElement("select");
  select.setAttribute("aria-label", label);
  for (const value of values) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value.toUpperCase();
    option.selected = value === selected;
    select.append(option);
  }
  select.addEventListener("change", (event) => onChange(event.target.value));
  return select;
}

function numberInput(label, value, onChange) {
  const input = document.createElement("input");
  input.type = "number";
  input.step = "1";
  input.value = value;
  input.setAttribute("aria-label", label);
  input.addEventListener("input", (event) => onChange(event.target.valueAsNumber));
  return input;
}

function renderSwarmConfig() {
  droneConfigs.replaceChildren();
  swarmDrones.forEach((drone, index) => {
    const card = document.createElement("section");
    card.className = "drone-card";
    card.dataset.droneIndex = index;
    const heading = document.createElement("h3");
    heading.textContent = `${drone.drone_id} · ${drone.role.toUpperCase()}`;
    card.append(heading);
    const fields = document.createElement("div");
    fields.className = "drone-fields";
    const role = makeSelect(`${drone.drone_id} role`, ["primary", "reserve"], drone.role, (value) => {
      drone.role = value;
      heading.textContent = `${drone.drone_id} · ${drone.role.toUpperCase()}`;
    });
    const law = makeSelect(`${drone.drone_id} law`, ["pd", "zem", "early"], drone.law, (value) => { drone.law = value; });
    const strategy = makeSelect(`${drone.drone_id} strategy`, ["pursuit", "corner"], drone.strategy, (value) => { drone.strategy = value; });
    const x = numberInput(`${drone.drone_id} start east`, drone.position[0], (value) => { drone.position[0] = value; });
    const y = numberInput(`${drone.drone_id} start north`, drone.position[1], (value) => { drone.position[1] = value; });
    fields.append(role, law, strategy, x, y);
    card.append(fields);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "tertiary";
    remove.textContent = `Remove ${drone.drone_id}`;
    remove.addEventListener("click", () => {
      swarmDrones.splice(index, 1);
      renderSwarmConfig();
    });
    card.append(remove);
    droneConfigs.append(card);
  });
}

function updateSwarmStats(result) {
  document.querySelector("#swarm-status").textContent = result.status;
  document.querySelector("#swarm-time").textContent = `${result.time_s.toFixed(1)} s`;
  document.querySelector("#swarm-energy").textContent = `${result.total_energy_spent_j.toFixed(2)} J`;
  document.querySelector("#swarm-handoffs").textContent = result.handoff_events;
  document.querySelector("#swarm-clamps").textContent = result.deconfliction_clamps;
  document.querySelector("#swarm-comm-holds").textContent = result.comm_fault_holds;
  document.querySelector("#swarm-reacquire-events").textContent = result.reacquire_events;
  document.querySelector("#swarm-reacquired").textContent = result.reacquired;
  document.querySelector("#swarm-closest").textContent = Number.isFinite(result.closest_pair_distance_m) ? `${result.closest_pair_distance_m.toFixed(2)} m` : "—";
  document.querySelector("#swarm-collisions").textContent = result.collision_events;
  document.querySelector("#swarm-aborted").textContent = result.aborted_drones;
}

function renderSwarmResult(result) {
  const paths = document.querySelector("#swarm-paths");
  const drones = document.querySelector("#swarm-drones");
  paths.replaceChildren();
  drones.replaceChildren();
  result.drones.forEach((drone, index) => {
    const color = swarmColors[index % swarmColors.length];
    const polyline = document.createElementNS("http://www.w3.org/2000/svg", "path");
    const points = drone.path.map((point) => projectSwarm(point));
    polyline.setAttribute("d", points.map((point, i) => `${i ? "L" : "M"}${point[0].toFixed(1)} ${point[1].toFixed(1)}`).join(" "));
    polyline.setAttribute("fill", "none");
    polyline.setAttribute("stroke", color);
    polyline.setAttribute("stroke-width", drone.strategy === "corner" ? "3" : "2");
    polyline.setAttribute("stroke-dasharray", drone.strategy === "corner" ? "8 6" : "3 5");
    polyline.setAttribute("opacity", "0.85");
    paths.append(polyline);
    const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
    const [x, y] = projectSwarm(drone.position_m);
    group.setAttribute("transform", `translate(${x} ${y})`);
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("r", drone.active ? "9" : "6");
    circle.setAttribute("fill", color);
    const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
    label.setAttribute("x", "13");
    label.setAttribute("y", "4");
    label.setAttribute("class", "map-label");
    label.textContent = `${drone.drone_id} · ${drone.law.toUpperCase()}`;
    group.append(circle, label);
    drones.append(group);
  });
  const target = document.querySelector("#swarm-target");
  const [tx, ty] = projectSwarm(result.target_position_m);
  target.setAttribute("transform", `translate(${tx} ${ty})`);
  updateSwarmStats(result);
}

document.querySelector("#apply-profile").addEventListener("click", () => {
  swarmDrones = recommendSwarm(swarmProfile.value);
  renderSwarmConfig();
  swarmMessageSet("", `Recommended ${swarmProfile.value} roles and laws applied locally.`);
});

document.querySelector("#add-drone").addEventListener("click", () => {
  if (swarmDrones.length >= 4) {
    swarmMessageSet("error", "A maximum of four drones is supported in this prototype.");
    return;
  }
  const index = swarmDrones.length;
  swarmDrones.push({
    drone_id: droneNames[index], role: "reserve", law: "pd", strategy: "pursuit",
    position: [index * 10, 20 + index * 10], velocity: [0, 0], max_speed: 28, max_accel: 14, energy_budget: 18000,
  });
  renderSwarmConfig();
});

runSwarmButton.addEventListener("click", () => {
  if (swarmTimer) clearInterval(swarmTimer);
  runSwarmButton.disabled = true;
  swarmMessageSet("", "Running deterministic swarm simulation locally…");
  const faultSteps = document.querySelector("#comm-fault-toggle").checked ? [0, 1, 2] : [];
  swarmResult = simulateSwarm(swarmDrones, swarmProfile.value, {
    faultSteps,
    reacquire: document.querySelector("#reacquire-toggle").checked,
  });
  if (swarmResult.status === "INVALID") {
    runSwarmButton.disabled = false;
    swarmMessageSet("error", swarmResult.error);
    return;
  }
  const frames = swarmResult.frames;
  let frameIndex = 0;
  const draw = () => {
    const frame = frames[Math.min(frameIndex, frames.length - 1)];
    const current = {
      ...swarmResult,
      time_s: frame.time_s,
      target_position_m: frame.target,
      drones: swarmResult.drones.map((drone, index) => ({
        ...drone,
        position_m: frame.drones[index].position,
        active: frame.drones[index].active,
        status: frame.drones[index].status,
        energy_spent_j: frame.drones[index].energy,
      })),
    };
    renderSwarmResult(current);
    frameIndex += 1;
    if (frameIndex >= frames.length) {
      clearInterval(swarmTimer);
      swarmTimer = null;
      runSwarmButton.disabled = false;
      renderSwarmResult(swarmResult);
      swarmMessageSet(
        swarmResult.status === "INTERCEPTED" ? "success" : "error",
        `${swarmResult.status}: ${frames.length} frames · ${swarmResult.drones.length} drones · total energy ${swarmResult.total_energy_spent_j.toFixed(2)} J. No command was sent.`,
      );
    }
  };
  draw();
  swarmTimer = setInterval(draw, 60);
});

document.querySelector("#reset-swarm").addEventListener("click", () => {
  if (swarmTimer) clearInterval(swarmTimer);
  swarmTimer = null;
  swarmDrones = recommendSwarm(swarmProfile.value);
  runSwarmButton.disabled = false;
  renderSwarmConfig();
  document.querySelector("#swarm-paths").replaceChildren();
  document.querySelector("#swarm-drones").replaceChildren();
  document.querySelector("#swarm-target").setAttribute("transform", "translate(400 225)");
  for (const [id, value] of Object.entries({
    "#swarm-status": "READY", "#swarm-time": "0.0 s", "#swarm-energy": "0.0 J",
    "#swarm-handoffs": "0", "#swarm-clamps": "0", "#swarm-comm-holds": "0",
    "#swarm-closest": "—", "#swarm-collisions": "0", "#swarm-aborted": "0",
    "#swarm-reacquire-events": "0", "#swarm-reacquired": "0",
  })) document.querySelector(id).textContent = value;
  swarmMessageSet("", "Configure roles, laws, and starting positions, then run locally. No command is sent.");
});

renderSwarmConfig();
