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

test('connects each visible tooltip to its marker and follows map movement', () => {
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
  const tooltip = {
    options: {offset: [0, 0]},
    getElement: () => ({getBoundingClientRect: () => ({width: 80, height: 30})}),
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
  const svg = pane.children[0];
  assert.equal(svg.children.length, 1);
  const line = svg.children[0].children[0].attributes;
  assert.deepEqual([line.x1, line.y1, line.x2, line.y2], ['100', '100', '100', '90']);

  markerX = 150;
  handlers.move();
  assert.equal(svg.children[0].children[0].attributes.x1, '150');
  map.seatLabels.setVisible(false);
  assert.equal(svg.style.display, 'none');
});
