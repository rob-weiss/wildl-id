const test = require('node:test');
const assert = require('node:assert/strict');
const {layoutSeatLabels} = require('../web/camera_map_labels.js');

function overlaps(a, b) {
  return a.x < b.x + b.width && b.x < a.x + a.width &&
    a.y < b.y + b.height && b.y < a.y + a.height;
}

test('separates nearby labels using their measured sizes', () => {
  const labels = [
    {x: 150, y: 120, width: 110, height: 24},
    {x: 160, y: 125, width: 80, height: 32},
    {x: 170, y: 130, width: 140, height: 24},
  ];
  const placed = layoutSeatLabels(labels, {width: 420, height: 320});
  assert.equal(placed.length, labels.length);
  for (let i = 0; i < placed.length; i++) {
    assert.ok(placed[i].x >= 0 && placed[i].y >= 0);
    assert.ok(placed[i].x + placed[i].width <= 420);
    assert.ok(placed[i].y + placed[i].height <= 320);
    for (let j = 0; j < i; j++) assert.equal(overlaps(placed[i], placed[j]), false);
  }
});

test('returns every label when the map cannot fit them', () => {
  const labels = Array.from({length: 4}, () => ({x: 20, y: 20, width: 80, height: 40}));
  const placed = layoutSeatLabels(labels, {width: 40, height: 40});
  assert.equal(placed.length, labels.length);
  assert.ok(placed.every(label => Number.isFinite(label.x) && Number.isFinite(label.y)));
});

test('keeps every label directly attached to its marker in eight directions', () => {
  const labels = [
    {x: 150, y: 120, width: 110, height: 24},
    {x: 160, y: 125, width: 80, height: 32},
    {x: 170, y: 130, width: 140, height: 24},
  ];
  const placed = layoutSeatLabels(labels, {width: 420, height: 320});
  for (let i = 0; i < labels.length; i++) {
    const point = labels[i];
    const rect = placed[i];
    const dx = Math.max(rect.x - point.x, 0, point.x - rect.x - rect.width);
    const dy = Math.max(rect.y - point.y, 0, point.y - rect.y - rect.height);
    assert.equal(Math.max(dx, dy), 7);
    assert.ok(Math.min(dx, dy) === 0 || Math.min(dx, dy) === 7);
  }
});

test('orients each visible label tail towards its marker', () => {
  const vm = require('node:vm');
  const fs = require('node:fs');
  const makeElement = () => ({
    style: {},
    attributes: {},
    children: [],
    setAttribute(name, value) { this.attributes[name] = String(value); },
    appendChild(child) { this.children.push(child); },
    replaceChildren(...children) { this.children = children; },
  });
  const element = {
    dataset: {},
    getBoundingClientRect: () => ({width: 80, height: 30}),
  };
  const tooltip = {
    options: {offset: [0, 0]},
    getElement: () => element,
    update() { this.updated = true; },
  };
  const marker = {
    options: {seatLabel: true},
    getTooltip: () => tooltip,
    getLatLng: () => ({}),
  };
  let visible = false;
  let markerX = 100;
  const pane = makeElement();
  const handlers = {};
  const map = {
    getContainer: () => ({classList: {
      contains: () => visible,
      toggle: (_, value) => { visible = value; },
    }}),
    eachLayer: callback => callback(marker),
    latLngToContainerPoint: () => ({x: markerX, y: 100}),
    containerPointToLayerPoint: () => ({x: 0, y: 0}),
    getSize: () => ({x: 300, y: 300}),
    getZoom: () => 10,
    createPane: () => pane,
    on: (names, callback) => names.split(' ').forEach(name => { handlers[name] = callback; }),
  };
  const context = {
    window: {},
    document: {createElementNS: () => makeElement()},
    requestAnimationFrame: callback => callback(),
  };
  vm.runInNewContext(fs.readFileSync(require.resolve('../web/camera_map_labels.js'), 'utf8'), context);
  context.window.installSeatLabels(map);
  map.seatLabels.setVisible(true);
  assert.equal(tooltip.updated, true);
  assert.notDeepEqual(Array.from(tooltip.options.offset), [0, 0]);
  assert.equal(element.dataset.seatDirection, 'n');
  assert.equal(pane.children.length, 0);
  markerX = 150;
  handlers.move();
  assert.equal(element.dataset.seatDirection, 'n');
  map.seatLabels.setVisible(false);
  assert.equal(visible, false);
});

test('keeps indicator geometry at a constant screen size after zoom and redraw', () => {
  const vm = require('node:vm');
  const fs = require('node:fs');
  const handlers = {};
  const center = {lat: 1, lng: 2};
  function indicator() {
    let points = [[center, {lat: 1.01, lng: 2.02}]];
    return {
      options: {seatIndicator: [center.lat, center.lng]},
      getLatLngs: () => points,
      setLatLngs: value => { points = value; },
    };
  }
  const first = indicator();
  const layers = [first];
  let zoom = 10;
  const pane = {style: {}, appendChild() {}};
  const map = {
    on(names, callback) { names.split(' ').forEach(name => { handlers[name] = callback; }); },
    eachLayer(callback) { layers.forEach(callback); },
    getZoom: () => zoom,
    project: (point, level) => ({x: point.lng * 2 ** level, y: point.lat * 2 ** level}),
    unproject: (point, level) => ({lat: point.y / 2 ** level, lng: point.x / 2 ** level}),
    getContainer: () => ({classList: {contains: () => false}}),
    createPane: () => pane,
  };
  const context = {
    window: {},
    document: {createElementNS: () => ({style: {}, appendChild() {}, setAttribute() {}})},
    requestAnimationFrame: callback => callback(),
  };
  vm.runInNewContext(fs.readFileSync(require.resolve('../web/camera_map_labels.js'), 'utf8'), context);
  context.window.installSeatLabels(map);
  function screenSize(layer) {
    const [start, end] = layer.getLatLngs()[0];
    return [
      (end.lng - start.lng) * 2 ** zoom,
      (end.lat - start.lat) * 2 ** zoom,
    ];
  }
  const initial = screenSize(first);
  const sameSize = layer => screenSize(layer).forEach((value, index) => {
    assert.ok(Math.abs(value - initial[index]) < 1e-8);
  });
  zoom = 12;
  handlers.zoomend();
  sameSize(first);
  const redrawn = indicator();
  layers.push(redrawn);
  handlers.layeradd({layer: redrawn});
  sameSize(redrawn);
  zoom = 8;
  handlers.zoomend();
  sameSize(first);
  sameSize(redrawn);
});
