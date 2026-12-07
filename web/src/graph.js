import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const COLORS = ['#9be5b7', '#f6b77b', '#9ebcff', '#f29bc4', '#c7adf6', '#f0d693', '#97d9df', '#efa699'];
const GUIDE_COLOR = '#b9f0e8';
const DEFAULT_COLOR = '#a1d8ce';

export function clusterColor(index) {
  return COLORS[index % COLORS.length];
}

export function nodeColor(node) {
  if (node.type === 'guide') return GUIDE_COLOR;
  if (Number.isInteger(node.cluster)) return clusterColor(node.cluster);
  return DEFAULT_COLOR;
}

function decentralizedEdges(data, nodes) {
  const edges = new Map();
  function add(a, b, cluster) {
    if (a === b || !nodes.has(a) || !nodes.has(b)) return;
    const key = JSON.stringify(a < b ? [a, b] : [b, a]);
    if (!edges.has(key)) edges.set(key, { a, b, cluster });
  }
  for (const [a, b] of data.topologies.decentralized) add(a, b, true);
  for (const note of data.nodes) {
    for (const { targets } of note.references) {
      for (const target of targets) add(note.id, target, false);
    }
  }
  return [...edges.values()];
}

function glowTexture() {
  const image = document.createElement('canvas');
  image.width = image.height = 64;
  const context = image.getContext('2d');
  const gradient = context.createRadialGradient(32, 32, 1, 32, 32, 32);
  gradient.addColorStop(0, 'rgba(255,255,255,.65)');
  gradient.addColorStop(.28, 'rgba(255,255,255,.33)');
  gradient.addColorStop(1, 'rgba(255,255,255,0)');
  context.fillStyle = gradient;
  context.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(image);
}

export class CareerGraph {
  constructor(layer, labels, data, selectNode, previewNote) {
    this.layer = layer;
    this.selectNode = selectNode;
    this.previewNote = previewNote;
    this.selected = null;
    this.connected = new Set();
    this.hovered = null;
    this.mouseHover = null;
    this.handHover = undefined;
    this.matches = null;
    this.rotating = false;
    this.lastFrame = null;
    this.projected = new THREE.Vector3();
    this.scene = new THREE.Scene();
    this.network = new THREE.Group();
    this.scene.add(this.network);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 180);
    this.renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x000000, 0);
    layer.append(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.controls.enablePan = false;
    this.controls.minDistance = 11;
    this.controls.maxDistance = 88;

    const sphere = new THREE.SphereGeometry(1, 18, 14);
    const diamond = new THREE.OctahedronGeometry(1);
    const glow = glowTexture();
    this.nodes = new Map(data.nodes.map(note => {
      const object = new THREE.Group();
      const color = nodeColor(note);
      const mesh = new THREE.Mesh(note.type === 'guide' ? diamond : sphere,
        new THREE.MeshBasicMaterial({ color, transparent: true }));
      const halo = new THREE.Sprite(new THREE.SpriteMaterial({
        color, map: glow, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      const label = document.createElement('span');
      label.className = 'node-label';
      const fullLabel = document.createElement('span');
      const compactLabel = document.createElement('span');
      fullLabel.className = 'label-full';
      compactLabel.className = 'label-compact';
      fullLabel.textContent = note.title;
      compactLabel.textContent = note.isHub ? `Group ${note.cluster + 1}` : note.title;
      label.append(fullLabel, compactLabel);
      label.hidden = true;
      labels.append(label);
      object.add(mesh, halo);
      this.network.add(object);
      object.position.set(...note.decentralizedPos);
      return [note.id, { note, object, mesh, halo, label, screen: { x: 0, y: 0, visible: false } }];
    }));

    this.edges = decentralizedEdges(data, this.nodes);
    this.lines = this.makeLines();
    this.updateEdges();
    this.updateAppearance();
    this.bindPointer();
    this.resize();
    this.reset();
    new ResizeObserver(() => this.resize()).observe(layer);
    this.renderer.setAnimationLoop(time => this.draw(time));
  }

  bindPointer() {
    const canvas = this.renderer.domElement;
    let start = null;
    canvas.addEventListener('pointerdown', event => {
      start = { x: event.clientX, y: event.clientY };
    });
    canvas.addEventListener('pointermove', event => {
      if (event.buttons || event.pointerType === 'touch') return;
      const bounds = canvas.getBoundingClientRect();
      this.setHover(this.pick(event.clientX - bounds.left, event.clientY - bounds.top, 14));
    });
    canvas.addEventListener('pointerleave', () => this.setHover(null));
    canvas.addEventListener('pointercancel', () => { start = null; });
    canvas.addEventListener('pointerup', event => {
      if (event.button === 0 && start && Math.hypot(event.clientX - start.x, event.clientY - start.y) < 6) {
        const bounds = canvas.getBoundingClientRect();
        const id = this.pick(event.clientX - bounds.left, event.clientY - bounds.top, 16);
        if (id) this.selectNode(id, event.pointerType === 'touch');
      }
      start = null;
    });
  }

  resize() {
    this.width = Math.max(1, this.layer.clientWidth);
    this.height = Math.max(1, this.layer.clientHeight);
    this.camera.aspect = this.width / this.height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(this.width, this.height, false);
  }

  reset() {
    const halfFov = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const distance = Math.max(8 / halfFov / .78, 9 / (halfFov * this.camera.aspect * .88)) + 2;
    this.rotating = false;
    this.network.rotation.y = 0;
    this.controls.target.set(0, 0, 0);
    this.camera.position.set(0, 0, distance);
    this.controls.update();
  }

  zoomBy(scale) {
    if (scale > 1) this.controls.dollyIn(1 / scale);
    if (scale < 1) this.controls.dollyOut(scale);
  }

  setRotating(rotating) {
    this.rotating = rotating;
  }

  setSelection(id) {
    if (this.selected === id) return;
    this.selected = id;
    this.updateEdges();
    this.updateAppearance();
  }

  setHover(id, source = 'mouse') {
    if (source === 'hand') this.handHover = id;
    else this.mouseHover = id;
    const hovered = this.handHover === undefined ? this.mouseHover : this.handHover;
    if (this.hovered === hovered) return;
    this.hovered = hovered;
    const node = this.nodes.get(hovered);
    this.previewNote(node?.note, node?.screen);
    this.updateAppearance();
  }

  setMatches(matches) {
    this.matches = matches;
    this.updateAppearance();
  }

  updateAppearance() {
    for (const [id, node] of this.nodes) {
      const active = id === this.selected || id === this.hovered;
      const related = !this.selected || this.connected.has(id);
      const matches = !this.matches || this.matches.has(id);
      const opacity = active ? 1 : Math.min(related ? 1 : .48, matches ? 1 : .32);
      const hub = node.note.isHub;
      const radius = active ? .24 : hub ? .23 : node.note.type === 'guide' ? .18 : .135;
      node.mesh.material.opacity = opacity;
      node.mesh.scale.setScalar(radius);
      node.halo.material.opacity = (active ? .95 : hub ? .7 : .45) * opacity;
      node.halo.scale.setScalar(radius * 7);
      node.label.classList.toggle('selected', id === this.selected);
      node.label.classList.toggle('compact', !active && hub);
      node.label.classList.toggle('dimmed', opacity < 1);
    }
  }

  makeLines() {
    const positions = new Float32Array(this.edges.length * 6);
    this.edges.forEach(({ a, b }, index) => {
      this.nodes.get(a).object.position.toArray(positions, index * 6);
      this.nodes.get(b).object.position.toArray(positions, index * 6 + 3);
    });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(this.edges.length * 8), 4));
    const material = new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, depthWrite: false,
    });
    const lines = new THREE.LineSegments(geometry, material);
    this.network.add(lines);
    return lines;
  }

  updateEdges() {
    this.connected.clear();
    const colors = this.lines.geometry.getAttribute('color');
    const highlight = new THREE.Color('#edfff7');
    for (const [index, { a, b, cluster }] of this.edges.entries()) {
      const incident = a === this.selected || b === this.selected;
      if (incident) this.connected.add(a === this.selected ? b : a);
      const alpha = incident ? .98 : this.selected ? (cluster ? .27 : .18) : (cluster ? .69 : .33);
      for (const [end, id] of [a, b].entries()) {
        const color = incident ? highlight : this.nodes.get(id).mesh.material.color;
        colors.setXYZW(index * 2 + end, color.r, color.g, color.b, alpha);
      }
    }
    colors.needsUpdate = true;
  }

  pick(x, y, radius) {
    let distance = radius;
    let hit = null;
    for (const [id, { screen }] of this.nodes) {
      if (!screen.visible) continue;
      const candidate = Math.hypot(screen.x - x, screen.y - y);
      if (candidate < distance) {
        distance = candidate;
        hit = id;
      }
    }
    return hit;
  }

  draw(time) {
    const elapsed = this.lastFrame === null ? 0 : Math.min((time - this.lastFrame) / 1000, .05);
    this.lastFrame = time;
    if (this.rotating) this.network.rotation.y += .32 * elapsed;
    this.controls.update();
    this.camera.updateMatrixWorld();
    this.network.updateMatrixWorld();
    for (const [id, node] of this.nodes) {
      const { object, screen, note, label } = node;
      this.projected.setFromMatrixPosition(object.matrixWorld).project(this.camera);
      const { x, y, z } = this.projected;
      screen.x = (x + 1) * this.width / 2;
      screen.y = (1 - y) * this.height / 2;
      screen.visible = Math.abs(x) < 1 && Math.abs(y) < 1 && Math.abs(z) < 1;
      const active = id === this.selected || id === this.hovered;
      label.hidden = !screen.visible || !(active || note.isHub && (!this.matches || this.matches.has(id)));
      if (!label.hidden) {
        const labelWidth = label.offsetWidth;
        const spaceOnLeft = screen.x >= labelWidth + 14;
        const spaceOnRight = screen.x + labelWidth + 14 <= this.width;
        const putLeft = spaceOnLeft && (screen.x < this.width * .44 || !spaceOnRight);
        const left = putLeft ? screen.x - labelWidth - 11 : screen.x + 11;
        label.dataset.side = putLeft ? 'left' : 'right';
        const top = Math.min(this.height - label.offsetHeight - 3, Math.max(3, screen.y - label.offsetHeight / 2));
        label.style.transform = `translate(${Math.max(3, Math.min(this.width - labelWidth - 3, left))}px, ${top}px)`;
      }
    }
    this.renderer.render(this.scene, this.camera);
  }
}
