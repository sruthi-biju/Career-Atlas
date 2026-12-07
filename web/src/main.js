import { CareerGraph, clusterColor, nodeColor } from './graph.js';
import { HandTracking, mirroredCoverPoint } from './hand-tracking.js';
import './style.css';

const HAND_STATUS = {
  idle: 'Hand detected',
  point: 'Pointing',
  select: 'Two-finger select',
  pinch: 'Pinch zoom',
  fist: 'Fist',
  palm: 'Open palm',
};

const byId = id => document.getElementById(id);
const filterButtons = [...document.querySelectorAll('[data-filter]')];
const noteList = byId('note-list');
const search = byId('search');
const stage = byId('stage');
const status = byId('graph-status');
const webcam = byId('webcam');
const pointer = byId('hand-pointer');
const cameraButton = byId('camera-button');
const sidebar = byId('sidebar');
const preview = byId('note-preview');

let data, notes, graph;
let filter = 'all';
let cameraActive = false;
let previousFocus = null;
let previousHandPoint = null;
let lastPointedNote = null;
let handSelectionUsed = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function dot(className, color, guide = false) {
  const marker = element('i', '', `${className}${guide ? ' guide' : ''}`);
  marker.style.setProperty('--item-color', color);
  marker.setAttribute('aria-hidden', 'true');
  return marker;
}

function renderList() {
  const terms = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
  const results = data.nodes.filter(note => {
    if (filter !== 'all' && filter !== note.type) return false;
    const text = `${note.title} ${note.id}`.toLowerCase();
    return terms.every(term => text.includes(term));
  });
  const scroll = noteList.scrollTop;
  noteList.replaceChildren();
  for (const note of results) {
    const guide = note.type === 'guide';
    const button = element('button');
    button.type = 'button';
    button.dataset.noteId = note.id;
    const title = element('span');
    title.append(element('strong', note.title), element('small', guide ? 'Stream guide' : 'Career profile'));
    const arrow = element('span', '›', 'list-arrow');
    arrow.setAttribute('aria-hidden', 'true');
    button.append(dot('list-dot', nodeColor(note), guide), title, arrow);
    const row = element('li');
    row.append(button);
    noteList.append(row);
  }
  if (results.length === 0) noteList.append(element('li', 'No paths match your search.', 'empty'));
  noteList.scrollTop = scroll;
  byId('result-count').textContent = `${results.length} ${results.length === 1 ? 'path' : 'paths'}`;
  graph?.setMatches(results.length === data.nodes.length ? null : new Set(results.map(note => note.id)));
}

function legendItem(legend, label, color, guide = false) {
  const item = element('span');
  item.append(dot('legend-dot', color, guide), document.createTextNode(label));
  legend.append(item);
  return item;
}

function renderLegend() {
  const legend = byId('legend');
  data.clusters.forEach(({ hub, size }, index) => {
    const label = legendItem(legend, `Group ${index + 1}`, clusterColor(index));
    label.title = `${notes.get(hub).title} · ${size} careers`;
  });
  if (data.nodes.some(note => note.type === 'guide')) legendItem(legend, 'Stream guide', '#b9f0e8', true);
}

function noteContent(note, interactive) {
  const guide = note.type === 'guide';
  const body = document.createDocumentFragment();
  if (interactive) {
    const type = element('p', '', 'note-type');
    type.append(dot('list-dot', nodeColor(note), guide), document.createTextNode(
      guide ? 'Stream guide' : 'Career profile',
    ));
    body.append(type);
  }
  body.append(element('h2', note.title, 'detail-title'));
  if (note.summary) body.append(element('p', note.summary, 'note-summary'));

  for (const [label, value] of Object.entries(note.fields)) {
    const section = element('section', '', 'detail-section');
    section.append(element('h3', label), element('p', value));
    body.append(section);
  }
  if (note.references.length) {
    const section = element('section', '', 'detail-section');
    section.append(element('h3', guide ? 'Connects To' : 'Related Paths'));
    if (interactive) section.append(referenceList(note.references));
    else section.append(element('p', note.references.map(reference => reference.label).join(', ')));
    body.append(section);
  }
  return body;
}

function referenceList(references) {
  const list = element('ul', '', 'reference-list');
  for (const reference of references) {
    if (!reference.targets.length) {
      const row = element('li');
      row.append(element('span', reference.label));
      list.append(row);
    }
    for (const target of reference.targets) {
      const row = element('li');
      const label = reference.targets.length === 1 ? reference.label : notes.get(target).title;
      const button = element('button', label);
      button.type = 'button';
      button.addEventListener('click', () => selectNote(target, true));
      row.append(button);
      list.append(row);
    }
  }
  return list;
}

function previewNote(note, screen) {
  preview.hidden = !note;
  if (!note) return;
  preview.classList.toggle('is-left', screen.x > stage.clientWidth / 2);
  preview.replaceChildren(noteContent(note, false));
}

function selectNote(id, focus = false) {
  const note = notes?.get(id);
  if (!note) return;
  if (byId('details').hidden) previousFocus = document.activeElement?.dataset.noteId;
  graph?.setSelection(id);
  byId('detail-body').replaceChildren(noteContent(note, true));
  byId('browser-panel').hidden = true;
  const panel = byId('details');
  panel.hidden = false;
  panel.scrollTop = 0;
  if (focus) {
    byId('back-button').focus({ preventScroll: true });
    if (window.matchMedia('(max-width: 760px)').matches) sidebar.scrollIntoView({ block: 'nearest' });
  }
}

function closeDetails() {
  byId('details').hidden = true;
  byId('browser-panel').hidden = false;
  graph?.setSelection(null);
  const button = [...noteList.querySelectorAll('button')].find(item => item.dataset.noteId === previousFocus);
  (button || search).focus({ preventScroll: true });
}

function cameraStatus(active, message) {
  cameraActive = active;
  cameraButton.setAttribute('aria-pressed', String(active));
  byId('camera-button-label').textContent = active ? 'Disable camera' : 'Enable camera';
  byId('camera-indicator').classList.toggle('live', active);
  byId('camera-status').textContent = message;
  byId('input-guide').textContent = active ? 'Index to preview · Two fingers to select · Pinch to zoom · Fist to rotate · Palm to stop'
    : 'Drag to rotate · Scroll to zoom · Hover to preview';
}

function cameraError(error) {
  const messages = {
    NotAllowedError: 'Camera permission denied',
    NotFoundError: 'No camera found',
    NotReadableError: 'Camera is busy or unavailable',
  };
  cameraStatus(false, messages[error.name] || 'Hand tracking unavailable');
  console.warn('Hand tracking:', error.message);
}

function handleGesture(gesture) {
  if (!graph) return;
  if (gesture.rotate !== undefined) graph.setRotating(gesture.rotate);
  if (gesture.zoom !== undefined) graph.zoomBy(gesture.zoom);
  if (cameraActive) {
    const label = gesture.tracked ? HAND_STATUS[gesture.pose] : 'Hand tracking on';
    const text = graph.rotating ? `${label} · Rotating` : label;
    const cameraLabel = byId('camera-status');
    if (cameraLabel.textContent !== text) cameraLabel.textContent = text;
  }
  if (gesture.pose !== 'select') handSelectionUsed = false;
  if (!gesture.point) {
    previousHandPoint = null;
    pointer.hidden = true;
    graph.setHover(undefined, 'hand');
    if (gesture.pose !== 'point' && gesture.pose !== 'select') lastPointedNote = null;
    return;
  }
  const { clientWidth: width, clientHeight: height } = stage;
  const point = mirroredCoverPoint(gesture.point, webcam.videoWidth, webcam.videoHeight, width, height);
  if (previousHandPoint) {
    point.x = .67 * point.x + .33 * previousHandPoint.x;
    point.y = .67 * point.y + .33 * previousHandPoint.y;
  }
  previousHandPoint = point;
  const inside = point.x >= 0 && point.x <= width && point.y >= 0 && point.y <= height;
  const id = inside ? graph.pick(point.x, point.y, 33) : null;
  pointer.hidden = !inside;
  pointer.style.transform = `translate(${point.x}px, ${point.y}px) translate(-50%, -50%)`;
  pointer.classList.toggle('on-node', Boolean(id));
  pointer.classList.toggle('selecting', gesture.pose === 'select');
  graph.setHover(id, 'hand');

  const now = performance.now();
  if (gesture.pose === 'point' && !gesture.confirming && id) lastPointedNote = { id, ...point, time: now };
  if (gesture.pose === 'select' && !handSelectionUsed && inside) {
    const last = lastPointedNote;
    const keepTarget = last && now - last.time < 320 && Math.hypot(point.x - last.x, point.y - last.y) < 55;
    const target = keepTarget ? last.id : id;
    if (target) {
      selectNote(target);
      handSelectionUsed = true;
    }
  }
}

const tracking = new HandTracking(webcam, handleGesture, cameraError);

cameraButton.addEventListener('click', async () => {
  if (cameraActive) {
    tracking.stop();
    cameraStatus(false, 'Camera off');
    return;
  }
  cameraButton.disabled = true;
  byId('camera-button-label').textContent = 'Starting camera…';
  byId('camera-status').textContent = 'Waiting for camera and hand tracking';
  try {
    await tracking.start();
    cameraStatus(true, 'Hand tracking on');
  } catch (error) {
    cameraError(error);
  } finally {
    cameraButton.disabled = false;
  }
});

window.addEventListener('pagehide', () => {
  if (cameraActive) {
    tracking.stop();
    cameraStatus(false, 'Camera off');
  }
});

async function init() {
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}graph_data.json`, { cache: 'no-cache' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    data = await response.json();
    if (!Array.isArray(data.nodes) || !data.nodes.length) throw new Error('The graph contains no notes.');
  } catch (error) {
    status.textContent = 'Graph data couldn’t load. Run python build_graph.py and reload this page.';
    byId('result-count').textContent = 'Graph data unavailable';
    console.warn('Graph data:', error.message);
    return;
  }
  notes = new Map(data.nodes.map(note => [note.id, note]));
  const guides = data.nodes.filter(note => note.type === 'guide').length;
  byId('counts').textContent = `${data.nodes.length - guides} careers · ${guides} stream guides`;

  try {
    graph = new CareerGraph(byId('render-layer'), byId('labels'), data, selectNote, previewNote);
    const groups = `${data.clusters.length} ${data.clusters.length === 1 ? 'cluster' : 'clusters'}`;
    byId('graph-summary').textContent = `${groups} · ${graph.edges.length} connections`;
    status.hidden = true;
    cameraButton.disabled = false;
  } catch (error) {
    status.textContent = 'The 3D view needs WebGL. You can still search and read the notes.';
    byId('reset-view').disabled = true;
    console.warn('3D graph:', error.message);
  }

  for (const button of filterButtons) {
    button.addEventListener('click', () => {
      filter = button.dataset.filter;
      for (const item of filterButtons) item.setAttribute('aria-pressed', String(item === button));
      noteList.scrollTop = 0;
      renderList();
    });
  }
  byId('reset-view').addEventListener('click', () => graph?.reset());
  byId('back-button').addEventListener('click', closeDetails);
  noteList.addEventListener('click', event => {
    const button = event.target.closest('button[data-note-id]');
    if (button) selectNote(button.dataset.noteId, true);
  });
  search.addEventListener('input', () => {
    noteList.scrollTop = 0;
    renderList();
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !byId('details').hidden) closeDetails();
  });
  renderLegend();
  renderList();
}

init();
