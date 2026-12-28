export const LIMITS = Object.freeze({
  east: [-100, 100],
  north: [-100, 100],
  up: [0, 120],
  yaw: [-180, 180],
});

export const DEFAULT_GOAL = Object.freeze({ east: 60, north: 35, up: 25, yaw: 35 });

export function validateGoal(goal) {
  for (const [axis, [minimum, maximum]] of Object.entries(LIMITS)) {
    const value = goal[axis];
    if (typeof value !== "number" || !Number.isFinite(value)) {
      return `${axis} must be a finite number`;
    }
    if (value < minimum || value > maximum) {
      return `${axis} must be between ${minimum} and ${maximum}`;
    }
  }
  return null;
}

export function commitGoal(goal, mission) {
  const invalid = validateGoal(goal);
  if (invalid) return { accepted: false, error: invalid };
  if (!mission || mission.status !== "TRACKING") {
    return { accepted: false, error: "Waypoint commit requires TRACKING state" };
  }
  if (!Number.isFinite(mission.age_s) || mission.age_s < 0) {
    return { accepted: false, error: "Mission timestamp is invalid" };
  }
  if (mission.age_s > 0.5) {
    return { accepted: false, error: `Mission state is stale (${mission.age_s.toFixed(1)} s)` };
  }
  return { accepted: true, goal: { ...goal }, error: null };
}

export function projectGoal(goal, width = 800, height = 450) {
  const margin = 56;
  return {
    x: margin + ((goal.east - LIMITS.east[0]) / (LIMITS.east[1] - LIMITS.east[0])) * (width - 2 * margin),
    y: height - margin - ((goal.north - LIMITS.north[0]) / (LIMITS.north[1] - LIMITS.north[0])) * (height - 2 * margin),
  };
}

export function goalFromPoint(x, y, width = 800, height = 450) {
  const margin = 56;
  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
  const px = clamp(x, margin, width - margin);
  const py = clamp(y, margin, height - margin);
  const east = LIMITS.east[0] + ((px - margin) / (width - 2 * margin)) * (LIMITS.east[1] - LIMITS.east[0]);
  const north = LIMITS.north[0] + ((height - margin - py) / (height - 2 * margin)) * (LIMITS.north[1] - LIMITS.north[0]);
  return {
    east: Math.round(east),
    north: Math.round(north),
  };
}

export function goalPath(start, goal) {
  const midX = start.x + (goal.x - start.x) * 0.42;
  const midY = Math.min(start.y, goal.y) - 85;
  return `M ${start.x.toFixed(1)} ${start.y.toFixed(1)} Q ${midX.toFixed(1)} ${midY.toFixed(1)} ${goal.x.toFixed(1)} ${goal.y.toFixed(1)}`;
}

export function yawMarker(goal, angleDeg, length = 48) {
  const angle = angleDeg * Math.PI / 180;
  return {
    x2: goal.x + length * Math.cos(angle),
    y2: goal.y - length * Math.sin(angle),
  };
}
