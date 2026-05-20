const map = L.map('map', {
  zoomControl: true,
  preferCanvas: true,
  minZoom: 6,
  maxZoom: 16
});

const basemaps = {
  'OpenStreetMap': L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19,
    attribution: '© OpenStreetMap contributors'
  }),
  'CARTO Positron': L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png', {
    maxZoom: 20,
    attribution: '© OpenStreetMap contributors © CARTO'
  }),
  'CARTO Dark': L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
    maxZoom: 20,
    attribution: '© OpenStreetMap contributors © CARTO'
  })
};

basemaps['CARTO Positron'].addTo(map);

let velocityLayer = null;

fetch('data/metadata.json')
  .then(res => res.json())
  .then(meta => {
    const bounds = meta.leaflet_bounds;
    const defaultOpacity = meta.display?.default_opacity ?? 1.0;

    velocityLayer = L.tileLayer('tiles/{z}/{x}/{y}.png', {
      minZoom: meta.tiles.min_zoom,
      maxNativeZoom: meta.tiles.max_native_zoom,
      maxZoom: 16,
      tileSize: meta.tiles.tile_size,
      bounds: bounds,
      opacity: defaultOpacity,
      noWrap: true,
      errorTileUrl: 'assets/blank.png',
      attribution: 'InSAR velocity GeoTIFF'
    }).addTo(map);

    map.fitBounds(bounds, { padding: [36, 36] });

    L.control.layers(basemaps, { 'InSAR velocity': velocityLayer }, {
      collapsed: false,
      position: 'topright'
    }).addTo(map);

    document.getElementById('crs').textContent = meta.crs;
    document.getElementById('size').textContent = `${meta.width} × ${meta.height}`;
    document.getElementById('range').textContent =
      `${meta.color_stretch.vmin.toFixed(4)} ~ ${meta.color_stretch.vmax.toFixed(4)}`;
    document.getElementById('tiles').textContent = `${meta.tiles.created_tiles} tiles`;
    document.getElementById('vmin').textContent = meta.color_stretch.vmin.toFixed(4);
    document.getElementById('vmax').textContent = meta.color_stretch.vmax.toFixed(4);

    const opacityInput = document.getElementById('opacity');
    const opacityValue = document.getElementById('opacity-value');
    opacityInput.value = Math.round(defaultOpacity * 100);
    opacityValue.textContent = `${opacityInput.value}%`;
    opacityInput.addEventListener('input', () => {
      const opacity = Number(opacityInput.value) / 100;
      velocityLayer.setOpacity(opacity);
      opacityValue.textContent = `${opacityInput.value}%`;
    });
  });

L.Control.geocoder({
  placeholder: 'Place search',
  defaultMarkGeocode: true,
  position: 'topleft'
}).addTo(map);

map.on('mousemove', e => {
  document.getElementById('coord-box').textContent =
    `Lon: ${e.latlng.lng.toFixed(6)}, Lat: ${e.latlng.lat.toFixed(6)}`;
});

map.on('click', e => {
  L.popup()
    .setLatLng(e.latlng)
    .setContent(`<b>Location</b><br>Lon: ${e.latlng.lng.toFixed(6)}<br>Lat: ${e.latlng.lat.toFixed(6)}`)
    .openOn(map);
});

const infoCard = document.getElementById('info-card');
const showInfo = document.getElementById('show-info');

document.getElementById('close-info').addEventListener('click', () => {
  infoCard.style.display = 'none';
  showInfo.style.display = 'block';
});

showInfo.addEventListener('click', () => {
  infoCard.style.display = 'block';
  showInfo.style.display = 'none';
});

document.getElementById('feature-link').addEventListener('click', e => {
  e.preventDefault();
  infoCard.style.display = 'block';
  showInfo.style.display = 'none';
});

document.getElementById('home-link').addEventListener('click', e => {
  e.preventDefault();
  if (velocityLayer && velocityLayer.options.bounds) {
    map.fitBounds(velocityLayer.options.bounds, { padding: [36, 36] });
  }
});
