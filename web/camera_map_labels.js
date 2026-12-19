function layoutSeatLabels(labels, bounds) {
  const placed = [];
  const gap = 7;

  for (const label of labels) {
    let best;
    let bestScore = Infinity;
    for (const [horizontal, vertical, direction] of [
      [0, -1, 'n'], [1, -1, 'ne'], [-1, -1, 'nw'], [1, 0, 'e'],
      [-1, 0, 'w'], [1, 1, 'se'], [-1, 1, 'sw'], [0, 1, 's'],
    ]) {
      const x = label.x + horizontal * gap -
        (horizontal < 0 ? label.width : horizontal === 0 ? label.width / 2 : 0);
      const y = label.y + vertical * gap -
        (vertical < 0 ? label.height : vertical === 0 ? label.height / 2 : 0);
      const rect = {x, y, width: label.width, height: label.height, direction};
      const overlap = placed.reduce((sum, other) => sum +
        Math.max(0, Math.min(x + rect.width, other.x + other.width) - Math.max(x, other.x)) *
        Math.max(0, Math.min(y + rect.height, other.y + other.height) - Math.max(y, other.y)), 0);
      const insideWidth = Math.max(0, Math.min(x + rect.width, bounds.width) - Math.max(x, 0));
      const insideHeight = Math.max(0, Math.min(y + rect.height, bounds.height) - Math.max(y, 0));
      const outside = rect.width * rect.height - insideWidth * insideHeight;
      const coveredMarkers = labels.filter(point =>
        point.x >= x - 7 && point.x <= x + rect.width + 7 &&
        point.y >= y - 7 && point.y <= y + rect.height + 7).length;
      const score = (overlap + outside) * 100 + coveredMarkers * 10000;
      if (score < bestScore) {
        best = rect;
        bestScore = score;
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
    // Measure every new indicator at the initial fitted zoom, including later redraws.
    const referenceZoom = map.getZoom();
    const rescale = layer => {
      if (!layer.options?.seatIndicator) return;
      const [lat, lng] = layer.options.seatIndicator;
      const anchor = {lat, lng};
      const reference = map.project(anchor, referenceZoom);
      if (!layer.seatIndicatorOffsets) {
        const offsets = points => points.map(point => {
          if (Array.isArray(point)) return offsets(point);
          const projected = map.project(point, referenceZoom);
          return {x: projected.x - reference.x, y: projected.y - reference.y};
        });
        layer.seatIndicatorOffsets = offsets(layer.getLatLngs());
      }
      const center = map.project(anchor, map.getZoom());
      const coordinates = points => points.map(point =>
        Array.isArray(point) ? coordinates(point) : map.unproject({
          x: center.x + point.x, y: center.y + point.y,
        }, map.getZoom()));
      layer.setLatLngs(coordinates(layer.seatIndicatorOffsets));
    };
    map.eachLayer(rescale);
    map.on('layeradd', event => rescale(event.layer));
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
        entries.push({tooltip, element, x: point.x, y: point.y, width: box.width, height: box.height});
      });
      const size = map.getSize();
      const positions = layoutSeatLabels(entries, {width: size.x, height: size.y});
      entries.forEach((entry, index) => {
        const position = positions[index];
        entry.element.dataset.seatDirection = position.direction;
        entry.tooltip.options.offset = [
          position.x + position.width / 2 - entry.x,
          position.y + position.height / 2 - entry.y,
        ];
        entry.tooltip.update();
      });
    };
    const schedule = () => {
      if (!scheduled) {
        scheduled = true;
        requestAnimationFrame(arrange);
      }
    };
    map.on('move zoom moveend resize tooltipopen', schedule);
    map.on('zoomend', () => {
      map.eachLayer(rescale);
      schedule();
    });
    map.seatLabels = {
      setVisible(visible) {
        map.getContainer().classList.toggle('map-labels-visible', visible);
        schedule();
      },
    };
    if (document.fonts) document.fonts.ready.then(schedule);
  };
}
