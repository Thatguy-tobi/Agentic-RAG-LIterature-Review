// Self-contained force-directed citation graph (no external libraries).
const SVGNS = "http://www.w3.org/2000/svg";
const svg = document.querySelector("#graph-svg");
const container = document.querySelector("#graph-container");
const includeAll = document.querySelector("#include-all");
const statusEl = document.querySelector("#graph-status");
let animationFrame = null;

function clientToSvg(event) {
  const rect = svg.getBoundingClientRect();
  const box = svg.viewBox.baseVal;
  return {
    x: ((event.clientX - rect.left) / rect.width) * box.width,
    y: ((event.clientY - rect.top) / rect.height) * box.height,
  };
}

function render(data) {
  if (animationFrame) cancelAnimationFrame(animationFrame);
  const width = container.clientWidth || 800;
  const height = container.clientHeight || 600;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.innerHTML = "";

  const nodes = (data.nodes || []).map((node, index) => ({
    ...node,
    x: width / 2 + Math.cos(index) * 140 + (Math.random() - 0.5) * 80,
    y: height / 2 + Math.sin(index) * 140 + (Math.random() - 0.5) * 80,
    vx: 0,
    vy: 0,
    fixed: false,
  }));
  if (!nodes.length) {
    statusEl.textContent = "No papers indexed yet. Run a research query first.";
    return;
  }
  const byId = new Map(nodes.map((node) => [node.id, node]));
  const edges = (data.edges || [])
    .filter((edge) => byId.has(edge.source) && byId.has(edge.target))
    .map((edge) => ({ source: byId.get(edge.source), target: byId.get(edge.target), type: edge.type }));

  statusEl.textContent = `${data.paper_count || 0} papers · ${data.reference_node_count || 0} shared references · ${edges.length} links`;

  const edgeEls = edges.map((edge) => {
    const line = document.createElementNS(SVGNS, "line");
    line.setAttribute("class", `graph-edge ${edge.type}`);
    svg.appendChild(line);
    return line;
  });

  const nodeEls = nodes.map((node) => {
    const group = document.createElementNS(SVGNS, "g");
    group.setAttribute("class", `graph-node ${node.type}`);
    const circle = document.createElementNS(SVGNS, "circle");
    circle.setAttribute("r", node.type === "paper" ? 12 : 6);
    group.appendChild(circle);
    const title = document.createElementNS(SVGNS, "title");
    title.textContent = node.label || "";
    group.appendChild(title);
    const label = document.createElementNS(SVGNS, "text");
    label.setAttribute("class", "graph-label");
    label.setAttribute("dx", node.type === "paper" ? 15 : 9);
    label.setAttribute("dy", 4);
    label.textContent = (node.label || "").slice(0, 42);
    group.appendChild(label);
    svg.appendChild(group);
    enableDrag(group, node);
    return { group, node };
  });

  let alpha = 1;
  let running = false;

  function step() {
    // Repulsion between every pair of nodes.
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const a = nodes[i];
        const b = nodes[j];
        let dx = a.x - b.x;
        let dy = a.y - b.y;
        const distSq = dx * dx + dy * dy + 0.01;
        const dist = Math.sqrt(distSq);
        const repulsion = 2600 / distSq;
        const fx = (dx / dist) * repulsion;
        const fy = (dy / dist) * repulsion;
        a.vx += fx;
        a.vy += fy;
        b.vx -= fx;
        b.vy -= fy;
      }
    }
    // Springs along edges.
    for (const edge of edges) {
      let dx = edge.target.x - edge.source.x;
      let dy = edge.target.y - edge.source.y;
      const dist = Math.sqrt(dx * dx + dy * dy) + 0.01;
      const force = 0.02 * (dist - 95);
      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;
      edge.source.vx += fx;
      edge.source.vy += fy;
      edge.target.vx -= fx;
      edge.target.vy -= fy;
    }
    // Gentle pull to centre, then integrate.
    for (const node of nodes) {
      if (node.fixed) {
        node.vx = 0;
        node.vy = 0;
        continue;
      }
      node.vx += (width / 2 - node.x) * 0.002;
      node.vy += (height / 2 - node.y) * 0.002;
      node.vx *= 0.85;
      node.vy *= 0.85;
      node.x += node.vx * alpha;
      node.y += node.vy * alpha;
      node.x = Math.max(20, Math.min(width - 20, node.x));
      node.y = Math.max(20, Math.min(height - 20, node.y));
    }
    draw();
    alpha *= 0.99;
    if (alpha > 0.02) {
      animationFrame = requestAnimationFrame(step);
    } else {
      running = false;
    }
  }

  function draw() {
    edges.forEach((edge, index) => {
      const line = edgeEls[index];
      line.setAttribute("x1", edge.source.x);
      line.setAttribute("y1", edge.source.y);
      line.setAttribute("x2", edge.target.x);
      line.setAttribute("y2", edge.target.y);
    });
    nodeEls.forEach(({ group, node }) => group.setAttribute("transform", `translate(${node.x}, ${node.y})`));
  }

  function startSim() {
    if (!running) {
      running = true;
      animationFrame = requestAnimationFrame(step);
    }
  }

  function enableDrag(group, node) {
    group.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      node.fixed = true;
      group.setPointerCapture(event.pointerId);
      const move = (moveEvent) => {
        const point = clientToSvg(moveEvent);
        node.x = point.x;
        node.y = point.y;
        alpha = Math.max(alpha, 0.25);
        startSim();
        draw();
      };
      const up = () => {
        node.fixed = false;
        group.removeEventListener("pointermove", move);
        group.removeEventListener("pointerup", up);
        alpha = Math.max(alpha, 0.25);
        startSim();
      };
      group.addEventListener("pointermove", move);
      group.addEventListener("pointerup", up);
    });
  }

  startSim();
}

async function loadGraph() {
  statusEl.textContent = "Loading…";
  try {
    const response = await fetch(`/api/graph?include_all=${includeAll.checked}`);
    const data = await response.json();
    if (data.error) {
      statusEl.textContent = `Could not load graph: ${data.error}`;
    }
    render(data);
  } catch (error) {
    statusEl.textContent = "Failed to load graph.";
  }
}

includeAll.addEventListener("change", loadGraph);
window.addEventListener("resize", () => {
  if (svg.childNodes.length) loadGraph();
});
loadGraph();
