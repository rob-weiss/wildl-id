function layoutSeatLabels(labels, bounds) {
  const placed = [];
  const gap = 10;

  for (const label of labels) {
    let best;
    let bestScore = Infinity;
    for (const distance of [gap, 32, 60, 100]) {
      for (const [horizontal, vertical] of [
        [0, -1], [1, -1], [-1, -1], [1, 0],
        [-1, 0], [1, 1], [-1, 1], [0, 1],
      ]) {
        const x = label.x + horizontal * distance -
          (horizontal < 0 ? label.width : horizontal === 0 ? label.width / 2 : 0);
        const y = label.y + vertical * distance -
          (vertical < 0 ? label.height : vertical === 0 ? label.height / 2 : 0);
        const rect = {x, y, width: label.width, height: label.height};
        const overlap = placed.reduce((sum, other) => sum +
          Math.max(0, Math.min(x + rect.width, other.x + other.width) - Math.max(x, other.x)) *
          Math.max(0, Math.min(y + rect.height, other.y + other.height) - Math.max(y, other.y)), 0);
        const insideWidth = Math.max(0, Math.min(x + rect.width, bounds.width) - Math.max(x, 0));
        const insideHeight = Math.max(0, Math.min(y + rect.height, bounds.height) - Math.max(y, 0));
        const outside = rect.width * rect.height - insideWidth * insideHeight;
        const coveredMarkers = labels.filter(point =>
          point.x >= x - 7 && point.x <= x + rect.width + 7 &&
          point.y >= y - 7 && point.y <= y + rect.height + 7).length;
        const score = (overlap + outside) * 100 + coveredMarkers * 10000 + distance;
        if (score < bestScore) {
          best = rect;
          bestScore = score;
        }
      }
    }
    placed.push(best);
  }
  return placed;
}

if (typeof module !== 'undefined') module.exports = {layoutSeatLabels};

if (typeof window !== 'undefined') {
  window.installSeatLabels = function (map) {
    if (map.seatLabels) return;
    const pane = map.createPane('seatLabelConnectors');
    pane.style.zIndex = '625';
    pane.style.pointerEvents = 'none';
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('aria-hidden', 'true');
    svg.style.position = 'absolute';
    svg.style.pointerEvents = 'none';
    svg.style.display = 'none';
    pane.appendChild(svg);
    let scheduled = false;
    const arrange = () => {
      scheduled = false;
      if (!map.getContainer().classList.contains('map-labels-visible')) return;
      const entries = [];
      map.eachLayer(marker => {
        if (!marker.options?.seatLabel) return;
        const tooltip = marker.getTooltip();
        const element = tooltip?.getElement();
        if (!element) return;
        const point = map.latLngToContainerPoint(marker.getLatLng());
        const box = element.getBoundingClientRect();
        entries.push({tooltip, x: point.x, y: point.y, width: box.width, height: box.height});
      });
      const size = map.getSize();
      const positions = layoutSeatLabels(entries, {width: size.x, height: size.y});
      const origin = map.containerPointToLayerPoint([0, 0]);
      svg.style.left = `${origin.x}px`;
      svg.style.top = `${origin.y}px`;
      svg.setAttribute('width', size.x);
      svg.setAttribute('height', size.y);
      const connectors = [];
      entries.forEach((entry, index) => {
        const position = positions[index];
        entry.tooltip.options.offset = [
          position.x + position.width / 2 - entry.x,
          position.y + position.height / 2 - entry.y,
        ];
        entry.tooltip.update();
        const x = Math.max(position.x, Math.min(entry.x, position.x + position.width));
        const y = Math.max(position.y, Math.min(entry.y, position.y + position.height));
        const group = document.createElementNS('http://www.w3.org/2000/svg', 'g');
        for (const [stroke, width] of [['#222', 4], ['#fff', 2]]) {
          const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
          for (const [name, value] of Object.entries({
            x1: entry.x, y1: entry.y, x2: x, y2: y, stroke, 'stroke-width': width,
          })) line.setAttribute(name, value);
          group.appendChild(line);
        }
        connectors.push(group);
      });
      svg.replaceChildren(...connectors);
    };
    const schedule = () => {
      if (!scheduled) {
        scheduled = true;
        requestAnimationFrame(arrange);
      }
    };
    map.on('move zoom moveend zoomend resize tooltipopen', schedule);
    map.seatLabels = {
      setVisible(visible) {
        map.getContainer().classList.toggle('map-labels-visible', visible);
        svg.style.display = visible ? '' : 'none';
        schedule();
      },
    };
    if (document.fonts) document.fonts.ready.then(schedule);
  };
}
