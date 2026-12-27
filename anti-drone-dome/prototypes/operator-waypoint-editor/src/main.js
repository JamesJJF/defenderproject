import {
  DEFAULT_GOAL,
  commitGoal,
  goalFromPoint,
  goalPath,
  projectGoal,
  validateGoal,
  yawMarker,
} from "./model.js";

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
